"""Public torch.distributed GPU API counters, not NCCL wire-byte profiling.

Counts Python calls separately by API, device group size, logical input bytes.
isend/irecv identities are deliberately preserved for torch P2POp validation.
Batched P2P tensors are counted via batch_isend_irecv; direct async P2P may
bypass the counter. Object metadata/CPU groups and preparation are excluded. Async operations
are counted at issue time; no added synchronization inside measured inference.
"""
import torch
import torch.distributed as dist

class LogicalCommunication:
    def __init__(self):self.original={};self.rows={};self.batch_depth=0
    def start(self):
        names=['all_gather','all_gather_into_tensor','all_reduce','reduce','broadcast','send','recv','batch_isend_irecv','all_to_all_single','reduce_scatter_tensor']
        for name in names:
            if not hasattr(dist,name):continue
            original=getattr(dist,name);self.original[name]=original
            def wrapped(*args,_name=name,_fn=original,**kw):
                tensors=[]
                if _name=='batch_isend_irecv':
                    for op in args[0]:
                        if op.tensor.is_cuda:self.record('batch_p2p_ops',op.tensor,op.group)
                    self.batch_depth+=1
                    try:return _fn(*args,**kw)
                    finally:self.batch_depth-=1
                if self.batch_depth:return _fn(*args,**kw)
                if _name in ['all_gather','all_gather_into_tensor','all_to_all_single','reduce_scatter_tensor']:
                    tensor=args[1] if len(args)>1 else kw.get('input_tensor',kw.get('tensor'))
                else:tensor=args[0] if args else kw.get('tensor')
                if isinstance(tensor,torch.Tensor) and tensor.is_cuda:self.record(_name,tensor,kw.get('group'))
                return _fn(*args,**kw)
            setattr(dist,name,wrapped)
        return self
    def record(self,name,tensor,group):
        size=dist.get_world_size(group) if dist.is_initialized() else 1
        key=f'{name}/group{size}';r=self.rows.setdefault(key,{'calls':0,'logical_tensor_bytes':0})
        r['calls']+=1;r['logical_tensor_bytes']+=tensor.numel()*tensor.element_size()
    def stop(self):
        for n,f in self.original.items():setattr(dist,n,f)
        return {'scope':'public GPU distributed APIs during timed inference; logical argument bytes, not wire bytes; aliases may bypass counters','by_api':self.rows}
