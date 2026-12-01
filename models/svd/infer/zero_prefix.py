"""True zero spatial-sync prefix, with explicit per-request local bootstrap.

Initial peer KV slots copy the current layer's LOCAL KV. Initial halo slots
replicate the current local edge. Initial GN uses local moments. None of these
is claimed to equal a real remote patch. All copies happen inside step0's timer;
untimed traversal records geometry only, and every generation overwrites slots.
CFG output assembly and final spatial synchronization remain required.
"""

def seed_views(module,tensor,kind):
    cfg=module.distri_config
    if not getattr(cfg,'zero_prefix',False) or module.counter!=0 or cfg.mode=='full_sync':
        raise RuntimeError('Cold bootstrap outside true zero-prefix step0')
    manager=module.comm_manager
    if module.buffer_list is None or module.idx is None or manager.handles[module.idx] is not None:
        raise RuntimeError('Bootstrap requires allocated, drained, exact layer cache')
    for view in module.buffer_list:
        if tuple(view.shape)!=tuple(tensor.shape) or view.dtype!=tensor.dtype or view.device!=tensor.device:
            raise RuntimeError('Bootstrap cache geometry/dtype/device mismatch')
        view.copy_(tensor.detach())
    audit=getattr(cfg,'zero_current_audit',None)
    if audit is not None:audit[kind+'_bootstrap_layers']+=1


def seed_boundary(module,x,torch):
    cfg=module.distri_config
    if module.is_first_layer or not cfg.zero_prefix or module.counter!=0 or cfg.mode=='full_sync':return
    manager=module.comm_manager
    if module.buffer_list is None and manager.buffer_list is not None:
        module.buffer_list=manager.get_buffer_list(module.idx)
    n=module.module.padding[0]
    if n==0:return
    # Remote top starts repeat our bottom edge; remote bottom ends repeat our
    # top edge. Global outer-image zero padding is still applied by the conv.
    top=x[:,:,:1,:].expand(-1,-1,n,-1)
    bottom=x[:,:,-1:,:].expand(-1,-1,n,-1)
    synthetic=torch.stack([bottom,top],dim=0)
    seed_views(module,synthetic,'halo')


def install_zero_prefix(unet,cfg,Attention,Conv,torch,dist):
    if cfg.warmup_steps!=-1 or not cfg.zero_prefix:raise RuntimeError('Require actual zero prefix')
    if getattr(cfg,'zero_prefix_installed',False):raise RuntimeError('Bootstrap already installed')
    cfg.zero_prefix_installed=True;cfg.zero_prefix_generations=[];cfg.zero_current_audit=None
    for module in list(unet.modules()):
        if isinstance(module,Attention):
            original=module.to_kv.forward
            def kv(*args,_owner=module,_original=original,**kwargs):
                value=_original(*args,**kwargs)
                if _owner.counter==0 and _owner.distri_config.mode!='full_sync':seed_views(_owner,value,'kv')
                return value
            module.to_kv.forward=kv
        elif isinstance(module,Conv):
            original=module.forward
            def conv(x,*args,_owner=module,_original=original,**kwargs):
                seed_boundary(_owner,x,torch)
                return _original(x,*args,**kwargs)
            module.forward=conv
    collective=dist.all_gather
    def audited_allgather(outputs,tensor,*args,**kwargs):
        row=cfg.zero_current_audit
        group=kwargs.get('group',args[0] if args else None)
        if row is not None:
            if group is cfg.batch_group:
                key='spatial_async_gathers' if kwargs.get('async_op',False) else 'spatial_sync_gathers'
                row[key]+=1
            elif group is None:row['cfg_prediction_gathers']+=1
        return collective(outputs,tensor,*args,**kwargs)
    dist.all_gather=audited_allgather
    original=unet.forward
    def forward(*args,**kwargs):
        check=unet.counter==0 and cfg.mode!='full_sync'
        if check:
            cfg.zero_current_audit=dict(spatial_sync_gathers=0,spatial_async_gathers=0,cfg_prediction_gathers=0,kv_bootstrap_layers=0,halo_bootstrap_layers=0,gn_bootstrap_layers=0)
        try:
            result=original(*args,**kwargs)
            if check:
                row=cfg.zero_current_audit
                assert row['spatial_sync_gathers']==0,('Unexpected first-step spatial full sync',row)
                assert row['kv_bootstrap_layers']==cfg.expected_kv_layers and row['halo_bootstrap_layers']>0 and row['gn_bootstrap_layers']>0,('Incomplete current-generation bootstrap',row)
                assert row['cfg_prediction_gathers']==1,('Mandatory CFG/spatial output assembly changed',row)
                cfg.zero_prefix_generations.append(dict(row))
            return result
        finally:
            if check:cfg.zero_current_audit=None
    unet.forward=forward
