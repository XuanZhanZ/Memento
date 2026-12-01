"""Common FP32 GN and native temporal-preserving SVD spatial extension.

SVD partitions width because 576-pixel height is not divisible at every UNet
scale for 2/4 ranks. Rotating each 2D convolution AND its weights implements
width halos while preserving the pretrained convolution's coordinate system.
"""
import math
import torch
from torch import distributed as dist, nn
from torch.nn import functional as F


def fp32_group_norm(self, x):
    cfg, module = self.distri_config, self.module
    if self.idx is not None and self.comm_manager.handles is not None:
        old = self.comm_manager.handles[self.idx]
        if old is not None:
            old.wait();self.comm_manager.handles[self.idx] = None
    n,c = x.shape[:2]
    grouped = x.float().reshape(n, module.num_groups, -1)
    moments = torch.stack([grouped.mean(-1,keepdim=True),grouped.square().mean(-1,keepdim=True)])
    if self.buffer_list is None:
        if self.comm_manager.buffer_list is None:
            self.idx = self.comm_manager.register_tensor(moments.shape, torch.float32, 'gn')
        else:self.buffer_list = self.comm_manager.get_buffer_list(self.idx)
    if self.buffer_list is None:
        full = moments
    elif cfg.mode == 'full_sync' or self.counter <= cfg.warmup_steps:
        dist.all_gather(self.buffer_list, moments, group=cfg.batch_group, async_op=False)
        full = sum(self.buffer_list)/cfg.n_device_per_batch
    elif getattr(cfg,'zero_prefix',False) and self.counter==0:
        from zero_prefix import seed_views
        seed_views(self,moments,'gn')
        full=moments
        self.comm_manager.enqueue(self.idx,moments)
    else:
        full = sum(self.buffer_list)/cfg.n_device_per_batch + moments-self.buffer_list[cfg.split_idx()]
        self.comm_manager.enqueue(self.idx, moments)
    mean, second = full[0],full[1]
    variance = second-mean.square()
    local_variance = moments[1]-moments[0].square()
    variance = torch.where(variance < 0, local_variance, variance).clamp_min(0)
    # PyTorch GroupNorm uses population variance (unbiased=False).
    output = ((grouped-mean)*torch.rsqrt(variance+module.eps)).reshape_as(x)
    affine_shape = [1,c]+[1]*(x.ndim-2)
    if module.affine:
        output = output*module.weight.float().view(affine_shape)+module.bias.float().view(affine_shape)
    self.counter += 1
    return output.to(x.dtype)


def lifecycle(Wrapper):
    original = Wrapper.forward
    def forward(self,*args,**kwargs):
        cfg,m = self.distri_config,self.comm_manager
        if self.counter == 0 and m is not None:m.reset_polling()
        old_mode = cfg.mode
        periodic=getattr(cfg,'otil_refresh',0)
        if periodic and self.counter>cfg.warmup_steps and self.counter%periodic==0:
            if m is not None:
                m.clear()
                m.reset_polling()
            cfg.mode = 'full_sync'
        if self.counter == getattr(cfg,'total_calls',10**9)-1 and cfg.final_sync:
            cfg.mode = 'full_sync'
        try:result = original(self,*args,**kwargs)
        finally:cfg.mode = old_mode
        if m is not None:
            if m.buffer_list is None:
                # First discarded traversal discovers shapes; every real
                # generation subsequently starts with fresh synchronous warmup.
                signature = [(tuple(s),str(dtype)) for dtype,inner in m.managers.items() for s in inner.shapes]
                members=[None]*cfg.n_device_per_batch
                dist.all_gather_object(members,signature,group=cfg.batch_group)
                assert all(s==signature for s in members),'Cross-rank tensor geometry mismatch'
                m.create_buffer()
            else:m.flush_tail()
        return result
    Wrapper.forward = forward


def make_svd_wrapper(BaseModel,BaseModule,Conv,SelfAttention,CrossAttention,GroupNorm):
    from diffusers.models.attention_processor import Attention
    from diffusers.models.unet_spatio_temporal_condition import UNetSpatioTemporalConditionOutput
    class WidthConv(BaseModule):
        def __init__(self,original,cfg,first):
            rotated = nn.Conv2d(original.in_channels,original.out_channels,
                tuple(reversed(original.kernel_size)),stride=tuple(reversed(original.stride)),
                padding=tuple(reversed(original.padding)),dilation=tuple(reversed(original.dilation)),
                groups=original.groups,bias=original.bias is not None,
                device=original.weight.device,dtype=original.weight.dtype)
            rotated.weight = nn.Parameter(original.weight.transpose(-2,-1).contiguous(),requires_grad=False)
            if original.bias is not None:rotated.bias = original.bias
            super().__init__(rotated,cfg)
            self.inner = Conv(rotated,cfg,is_first_layer=first)
        def forward(self,x,*args,**kwargs):
            return self.inner(x.transpose(-2,-1),*args,**kwargs).transpose(-2,-1)
    class SVDWrapper(BaseModel):
        @property
        def add_embedding(self):
            return self.model.add_embedding

        def __init__(self,model,cfg):
            assert cfg.spatial_axis == 'width'
            if cfg.n_device_per_batch==1:
                super().__init__(model,cfg)
                return
            for sub in model.modules():
                if isinstance(sub,nn.Conv3d):
                    assert sub.kernel_size[-2:] == (1,1), 'Spatial Conv3d halo unsupported'
            for name,module in list(model.named_modules()):
                if isinstance(module,BaseModule):continue
                for subname,sub in list(module.named_children()):
                    if isinstance(sub,nn.Conv2d) and sub.kernel_size != (1,1):
                        setattr(module,subname,WidthConv(sub,cfg,first=name=='' and subname=='conv_in'))
                    elif isinstance(sub,Attention):
                        # Native Diffusers has already reorganized temporal
                        # attention after this wrapper selects one CFG branch.
                        # Temporal attention spans frames for one local pixel;
                        # it needs neither spatial exchange nor a second CFG
                        # context remap.
                        if 'temporal_transformer_blocks' in name:continue
                        if subname=='attn1':wrapped=SelfAttention(sub,cfg)
                        elif subname=='attn2':wrapped=CrossAttention(sub,cfg)
                        else:raise ValueError(f'Unknown SVD attention {name}.{subname}')
                        setattr(module,subname,wrapped)
                    elif isinstance(sub,nn.GroupNorm):setattr(module,subname,GroupNorm(sub,cfg))
            super().__init__(model,cfg)
        def forward(self,sample,timestep,encoder_hidden_states,added_time_ids,return_dict=True,**kwargs):
            cfg=self.distri_config
            if cfg.split_batch:
                cfg.native_cfg_context=encoder_hidden_states
                assert sample.shape[0]==2
                branch=cfg.batch_idx()
                sample=sample[branch:branch+1]
                encoder_hidden_states=encoder_hidden_states[branch:branch+1]
                added_time_ids=added_time_ids[branch:branch+1]
                if torch.is_tensor(timestep) and timestep.ndim>0 and timestep.shape[0]==2:
                    timestep=timestep[branch:branch+1]
            result=self.model(sample,timestep,encoder_hidden_states=encoder_hidden_states,
                added_time_ids=added_time_ids,return_dict=False,**kwargs)[0].contiguous()
            cfg=self.distri_config
            if self.buffer_list is None:self.buffer_list=[torch.empty_like(result) for _ in range(cfg.world_size if cfg.split_batch else cfg.n_device_per_batch)]
            dist.all_gather(self.buffer_list,result,group=None if cfg.split_batch else cfg.batch_group,async_op=False)
            if cfg.split_batch:
                n=cfg.n_device_per_batch
                result=torch.cat([torch.cat(self.buffer_list[:n],dim=-1),torch.cat(self.buffer_list[n:],dim=-1)],dim=0)
            else:result=torch.cat(self.buffer_list,dim=-1)
            self.counter+=1
            return UNetSpatioTemporalConditionOutput(sample=result) if return_dict else (result,)
    return SVDWrapper
