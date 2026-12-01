"""Synchronous image K/V or a learned shared layer-step mask."""
import torch
import torch.distributed as dist
from spatial_sd3 import SpatialCoordinator as BaseCoordinator

class MementoSpatialCoordinator(BaseCoordinator):
    def __init__(self,world,rank,steps,policy=None):
        super().__init__(world,rank,steps,1,'memento',context_sync_interval=1)
        self.policy=policy
        self.reuse={tuple(x) for x in (policy or {}).get('reuse',[])}
        self._context_needs_sync=False;self.context_elided=0
        self._fresh_steps={}
    def reset_sample(self):
        super().reset_sample();self._fresh_steps.clear()
    def exchange(self,layer,kv):
        kv=kv.contiguous();state=self._state(layer,kv)
        frozen=(self.step,layer) in self.reuse
        self._context_needs_sync=frozen
        if frozen:
            if self._fresh_steps.get(layer)!=self.step-1:raise RuntimeError('Reuse before a fresh previous-step cache')
            self.skipped+=1
        else:
            dist.all_gather(state.buffers,kv,group=self.spatial_group)
            self.calls+=1;self.bytes_per_rank+=kv.numel()*kv.element_size()
            self.context_elided+=int(layer<23)
            self._fresh_steps[layer]=self.step
        pieces=list(state.buffers);pieces[self.spatial_rank]=kv
        return torch.cat(pieces,dim=1)
