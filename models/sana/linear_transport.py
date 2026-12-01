"""SANA linear attention, directed learned refresh gates, real communication caches.

Unlike softmax attention, ReLU linear attention has additive sufficient statistics
S = ReLU(K)^T [V,1]. Gather source S once, keep current local S, mix only remote
sources with the previous detached teacher S while learning. Inference caches
are owned per layer and sample. No whole-step noise reuse is used here.
"""
from types import MethodType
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
        combined=grad.contiguous().clone()
        dist.all_reduce(combined,group=ctx.group)
        return combined[ctx.rank].contiguous(),None


def gather(x,group):
    if torch.is_grad_enabled() and x.requires_grad:return GatherGrad.apply(x,group)
    rows=[torch.empty_like(x) for _ in range(dist.get_world_size(group))]
    dist.all_gather(rows,x.contiguous(),group=group)
    return torch.stack(rows)


def sufficient(k,v):
    return F.relu(k).float().transpose(-2,-1) @ F.pad(v.float(),(0,1),value=1.)


def evaluate(q,s):
    out=F.relu(q).float() @ s
    return out[...,:-1]/(out[...,-1:]+1e-15)


def mix(gathered,old,beta,destination):
    parts=[]
    for source in range(gathered.shape[0]):
        x=gathered[source]
        if source!=destination:x=beta[source]*x+(1-beta[source])*old[source]
        parts.append(x)
    return sum(parts)


class Scores(nn.Module):
    def __init__(self,steps,layers,spatial,device):
        super().__init__();initial=math.log(.95/.05)
        self.logits=nn.ParameterList([nn.Parameter(torch.full((layers,spatial),initial,device=device),requires_grad=t>0) for t in range(steps)])

    def row(self,t):return torch.ones_like(self.logits[t]) if t==0 else self.logits[t].sigmoid()
    def values(self):return torch.stack([self.row(t) for t in range(len(self.logits))])


class LinearProcessor:
    def __init__(self,controller,index):self.c=controller;self.index=index

    def __call__(self,attn,hidden_states,encoder_hidden_states=None,attention_mask=None,**kwargs):
        c=self.c;i=self.index
        assert encoder_hidden_states is None and attention_mask is None,'Only unmasked image self-attention is adapted'
        b,n,_=hidden_states.shape
        q=attn.to_q(hidden_states);k=attn.to_k(hidden_states);v=attn.to_v(hidden_states)
        if attn.norm_q is not None:q=attn.norm_q(q)
        if attn.norm_k is not None:k=attn.norm_k(k)
        inner=k.shape[-1];d=inner//attn.heads
        q=q.view(b,n,attn.heads,d).transpose(1,2)
        k=k.view(b,n,attn.heads,d).transpose(1,2)
        v=v.view(b,n,attn.heads,d).transpose(1,2)
        local=sufficient(k,v)
        if c.mode=='otil':
            # Fixed OTIL-style rotating subset of actual image K/V tokens.
            # All ranks send only the selected fresh K/V; receiver cache update
            # precedes sufficient-statistic reconstruction. This is not an
            # output mixing ablation and is not authors' official SANA code.
            if otil_full_refresh(c.t,20,c.otil_prefix,c.otil_refresh,final=False) or i not in c.token_cache:
                packed=torch.stack([k,v]);full=gather(packed,c.group).detach().clone()
                c.token_cache[i]=full;c.calls+=1;c.payload+=packed.numel()*packed.element_size()
            else:
                count=max(1,math.ceil(n*c.fraction));start=(c.t*count)%n
                idx=(torch.arange(count,device=k.device)+start)%n
                packed=torch.stack([k.index_select(2,idx),v.index_select(2,idx)])
                updates=gather(packed,c.group)
                c.token_cache[i].index_copy_(4,idx,updates)
                c.calls+=1;c.payload+=packed.numel()*packed.element_size()
            full=c.token_cache[i];parts=[]
            for source in range(c.p):
                kk,vv=(torch.stack([k,v]) if source==c.dest else full[source]).unbind(0)
                parts.append(sufficient(kk,vv))
            total=sum(parts)
        elif c.mode=='student':
            fresh=gather(local,c.group)
            beta=torch.ones(c.p,device=local.device) if c.force_fresh else c.scores.row(c.t)[i]
            old=c.previous[i].to(local.device) if not c.force_fresh else torch.zeros_like(fresh)
            total=mix(fresh,old,beta,c.dest)
        else:
            skip=c.mode=='memento' and (c.t,i) in c.skip
            if skip:
                assert i in c.cache and c.t-c.age[i]==1,'Missing or older-than-one-step reuse cache'
                remote=c.cache[i];c.skipped+=1
            else:
                if c.mode=='teacher':
                    remote=gather(local,c.group).detach().clone();message=local
                else:
                    # Use the same full-K/V representation as the fixed OTIL
                    # adapter in the comparison. Compact-stat communication
                    # is reserved for differentiable beta training here, so
                    # representation savings are not credited to beta reuse.
                    message=torch.stack([k,v]);full=gather(message,c.group)
                    remote=torch.stack([sufficient(*source.unbind(0)) for source in full]).detach().clone()
                c.cache[i]=remote;c.age[i]=c.t;c.calls+=1;c.payload+=local.numel()*local.element_size()
                c.payload+=message.numel()*message.element_size()-local.numel()*local.element_size()
            if c.mode=='teacher':c.current[i]=remote.detach().clone()
            total=sum(local if source==c.dest else remote[source] for source in range(c.p))
        out=evaluate(q,total).transpose(1,2).reshape(b,n,inner).to(hidden_states.dtype)
        out=attn.to_out[1](attn.to_out[0](out))
        if hidden_states.dtype==torch.float16:out=out.clamp(-65504,65504)
        return out


def halo_forward(wrapper,x,controller):
    """Differentiable raw-input halo with stock xDiT BF16 operation order.

    Keep local depthwise conv first, then add separate neighbor contributions.
    Concatenating an enlarged conv is algebraically equal but changes BF16
    rounding, which materially altered the generated diagnostic image.
    """
    residual=x;module=wrapper.module
    edges=torch.stack([x[:,:,0],x[:,:,-1]],dim=2).contiguous()
    other=gather(edges,controller.group)
    z=module.conv_depth(module.nonlinearity(module.conv_inverted(x)))
    first=z[:,:,:1];last=z[:,:,-1:]
    if controller.dest>0:
        raw=other[controller.dest-1,:,:,1:2]
        contribution=wrapper._pad_conv(raw,pad=[0,0,0,2])[:,:,1:2]
        first=first+contribution
    if controller.dest<controller.p-1:
        raw=other[controller.dest+1,:,:,0:1]
        contribution=wrapper._pad_conv(raw,pad=[0,0,2,0])[:,:,1:2]
        last=last+contribution
    assert z.shape[2]>=2
    z=torch.cat([first,z[:,:,1:-1],last],dim=2)
    z,gate=z.chunk(2,dim=1);z=module.conv_point(z*module.nonlinearity(gate))
    if module.norm_type=='rms_norm':z=module.norm(z.movedim(1,-1)).movedim(-1,1)
    return z+residual if module.residual_connection else z


class Controller:
    def __init__(self,transformer,group,cfg,dest,p):
        self.transformer=transformer;self.group=group;self.cfg=cfg;self.dest=dest;self.p=p
        self.layers=list(transformer.transformer_blocks);self.mode='fresh';self.t=0
        self.scores=Scores(20,len(self.layers),p,next(transformer.parameters()).device)
        self.force_fresh=False;self.skip=set();self.fraction=.75
        self.calls=0;self.payload=0;self.skipped=0
        for i,block in enumerate(self.layers):
            block.attn1.processor=LinearProcessor(self,i)
            ff=block.ff
            assert hasattr(ff,'module') and ff.module.__class__.__name__=='GLUMBConv',type(ff)
            ff.forward=MethodType(lambda this,x,*args,**kw:halo_forward(this,x,self),ff)
        self.reset()

    def reset(self):
        self.t=0;self.cache={};self.age={};self.token_cache={};self.previous={};self.current={}

    def install_inference(self,method='fresh',skip=(),fraction=.75,otil_prefix=2,otil_refresh=4):
        self.mode=method;self.skip=set(map(tuple,skip));self.fraction=fraction
        self.otil_prefix=otil_prefix;self.otil_refresh=otil_refresh
        if method=='otil' and not (0<fraction<=1 and 1<=otil_prefix<=20 and otil_refresh>=0):raise ValueError('Invalid OTIL configuration')
        stock=self.transformer.forward
        def forward(*args,**kwargs):
            out=stock(*args,**kwargs);self.t+=1;return out
        self.transformer.forward=forward
        return stock
