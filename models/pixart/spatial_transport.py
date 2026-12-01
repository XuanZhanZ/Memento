"""PixArt softmax spatial attention with directed teacher/student refresh gates.

Every rank owns one CFG branch and a contiguous height shard. Only remote K/V
are stale; local queries and local K/V always use the current hidden states.
Cached buffers belong to a layer and never alias a collective receive slab.
"""
from types import MethodType
from datetime import timedelta
import math
from memento_runtime import otil_full_refresh
import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F

class GatherGrad(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,group):
        ctx.group=group;ctx.rank=dist.get_rank(group)
        out=[torch.empty_like(x) for _ in range(dist.get_world_size(group))]
        dist.all_gather(out,x.contiguous(),group=group)
        return torch.stack(out)
    @staticmethod
    def backward(ctx,grad):
        combined=grad.contiguous().clone();dist.all_reduce(combined,group=ctx.group)
        return combined[ctx.rank].contiguous(),None

def gather(x,group=None):
    if torch.is_grad_enabled() and x.requires_grad:return GatherGrad.apply(x,group)
    out=[torch.empty_like(x) for _ in range(dist.get_world_size(group))]
    dist.all_gather(out,x.contiguous(),group=group)
    return torch.stack(out)

class Scores(nn.Module):
    def __init__(self,layers,p,device):
        super().__init__()
        self.logits=nn.ParameterList([nn.Parameter(torch.full((layers,p),math.log(.95/.05),device=device),requires_grad=t>0) for t in range(20)])
    def row(self,t):return torch.ones_like(self.logits[t]) if t==0 else self.logits[t].sigmoid()
    def values(self):return torch.stack([self.row(t) for t in range(20)])

def mix_parts(fresh,old,beta,dest):
    return torch.stack([fresh[s] if s==dest else (beta[s]*fresh[s].float()+(1-beta[s])*old[s].float()).to(fresh.dtype) for s in range(fresh.shape[0])])

class Processor:
    def __init__(self,c,layer):self.c=c;self.layer=layer
    def __call__(self,attn,hidden_states,encoder_hidden_states=None,attention_mask=None,**kwargs):
        c=self.c;i=self.layer
        assert encoder_hidden_states is None and attention_mask is None
        assert hidden_states.shape[:2]==(1,4096//c.p)
        assert all(getattr(attn,k,None) is None for k in ('spatial_norm','group_norm','norm_q','norm_k'))
        q,k,v=(fn(hidden_states) for fn in (attn.to_q,attn.to_k,attn.to_v))
        b,n,width=k.shape;dim=width//attn.heads
        local=torch.stack([k[0],v[0]],dim=1).contiguous()
        if c.mode=='student':
            fresh=gather(local,c.group)
            beta=torch.ones(c.p,device=local.device) if c.force_fresh else c.scores.row(c.t)[i]
            full=mix_parts(fresh,c.previous[i],beta,c.dest)
        elif c.mode=='otil':
            # Match Memento's mandatory full refresh at prefix, periodic steps and
            # the last step; differences come from token vs learned-layer reuse.
            if otil_full_refresh(c.t,20,c.otil_prefix,c.otil_refresh,final=True) or i not in c.cache:
                full=gather(local,c.group).detach().clone();c.cache[i]=full
                c.calls+=1;c.payload+=local.numel()*local.element_size()
            else:
                count=max(1,math.ceil(n*c.fraction));idx=(torch.arange(count,device=k.device)+c.t*count)%n
                message=local.index_select(0,idx).contiguous();updates=gather(message,c.group)
                c.cache[i].index_copy_(1,idx,updates);full=c.cache[i]
                c.calls+=1;c.payload+=message.numel()*message.element_size()
            full=full.clone();full[c.dest]=local
        else:
            skip=c.mode=='memento' and (c.t,i) in c.skip
            if c.mode in ('memento','slab_control'):
                # Treatment-only engineering variant. Each layer owns a
                # persistent contiguous receive tensor; it is never shared
                # with another layer or used before a fresh gather this sample.
                if i not in c.slabs:
                    c.slabs[i]=torch.empty((c.p,n,2,width),device=local.device,dtype=local.dtype)
                full=c.slabs[i]
                if skip:
                    assert i in c.cache and c.t-c.age[i]==1,'Stale or missing cache'
                    full[c.dest].copy_(local);c.skipped+=1
                else:
                    dist.all_gather_into_tensor(full.view(c.p*n,2,width),local,group=c.group)
                    c.cache[i]=full;c.age[i]=c.t
                    c.calls+=1;c.payload+=local.numel()*local.element_size()
            elif skip:
                assert i in c.cache and c.t-c.age[i]==1,'Stale or missing cache'
                full=c.cache[i].clone();full[c.dest]=local;c.skipped+=1
            else:
                full=gather(local,c.group)
                if c.mode in ('teacher','memento'):
                    c.cache[i]=full.detach().clone();c.age[i]=c.t
                c.calls+=1;c.payload+=local.numel()*local.element_size()
            if c.mode=='teacher':c.current[i]=full.detach().clone()
        kv=full.flatten(0,1)
        query=q.view(b,n,attn.heads,dim).transpose(1,2)
        key=kv[:,0].reshape(b,c.p*n,attn.heads,dim).transpose(1,2)
        val=kv[:,1].reshape(b,c.p*n,attn.heads,dim).transpose(1,2)
        assert abs(attn.scale-dim**-.5)<1e-8
        out=F.scaled_dot_product_attention(query,key,val,dropout_p=0.).transpose(1,2).reshape(b,n,width)
        out=attn.to_out[1](attn.to_out[0](out))
        if attn.residual_connection:out=out+hidden_states
        return out/attn.rescale_output_factor

class Controller:
    def __init__(self,transformer,world):
        self.transformer=transformer;self.world=world;self.p=world//2
        rank=dist.get_rank();self.cfg=rank//self.p;self.dest=rank%self.p
        groups=[dist.new_group(list(range(i*self.p,(i+1)*self.p)),timeout=timedelta(seconds=300)) for i in range(2)]
        self.group=groups[self.cfg];self.layers=list(transformer.transformer_blocks)
        assert len(self.layers)==28 and transformer.config.patch_size==2
        self.scores=Scores(len(self.layers),self.p,next(transformer.parameters()).device)
        self.mode='fresh';self.force_fresh=False;self.skip=set();self.fraction=.85
        self.slabs={}
        self.stock_forward=transformer.forward;pos=transformer.pos_embed
        assert pos.pos_embed.shape[1]==4096 and pos.flatten and not pos.layer_norm
        def local_pos(module,x):
            assert x.shape[-2:]==(128//self.p,128)
            seq=module.proj(x).flatten(2).transpose(1,2);n=4096//self.p
            return (seq+module.pos_embed[:,self.dest*n:(self.dest+1)*n]).to(seq.dtype)
        pos.forward=MethodType(local_pos,pos)
        for i,block in enumerate(self.layers):block.attn1.set_processor(Processor(self,i))
        transformer.forward=MethodType(lambda module,x,*aa,**kw:self.forward(x,*aa,**kw),transformer)
        self.reset()
    def reset(self):
        self.t=0;self.cache={};self.age={};self.previous={};self.current={}
        self.calls=0;self.payload=0;self.skipped=0
    def forward(self,x,*args,**kw):
        assert not args and x.shape==(2,4,128,128) and kw.get('return_dict',False) is False
        for key in ('encoder_hidden_states','encoder_attention_mask','timestep'):
            z=kw.get(key)
            if z is not None:
                assert z.shape[0]==2,(key,z.shape)
                kw[key]=z[self.cfg:self.cfg+1]
        cond=kw.get('added_cond_kwargs')
        if cond:kw['added_cond_kwargs']={k:v[self.cfg:self.cfg+1] if torch.is_tensor(v) and v.shape[0]==2 else v for k,v in cond.items()}
        h=128//self.p
        local=self.stock_forward(x[self.cfg:self.cfg+1,:,self.dest*h:(self.dest+1)*h].contiguous(),**kw)[0]
        parts=gather(local)
        packed=torch.cat([torch.cat(list(parts[i*self.p:(i+1)*self.p]),dim=2) for i in range(2)],dim=0)
        return (packed,)
    def install_inference(self,method='fresh',skip=(),fraction=.85,otil_prefix=3,otil_refresh=4):
        self.mode=method;self.skip=set(map(tuple,skip));self.fraction=fraction
        self.otil_prefix=otil_prefix;self.otil_refresh=otil_refresh
        if method=='otil' and not (0<fraction<=1 and 1<=otil_prefix<=20 and otil_refresh>=0):raise ValueError('Invalid OTIL configuration')
        original=self.transformer.forward
        def forward(*a,**kw):
            out=original(*a,**kw);self.t+=1;return out
        self.transformer.forward=forward

