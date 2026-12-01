"""Experimental directional KV transport for CFG2 x spatial2 DistriFusion.

No imports initialize CUDA. Installation must occur only inside an idle-guarded
worker. This uses NCCL send/recv APIs; NCCL_P2P_DISABLE=1 still selects the
host-staged transport, not native PCIe P2P. GPU validation remains required.
"""


class PendingKV:
    """Own payloads until work completes; publish a receive only on consumption."""

    def __init__(self, works, sent, received, destination):
        self.works = works
        self.sent = sent
        self.received = received
        self.destination = destination
        self.done = False

    def wait(self):
        if self.done:
            return
        for work in self.works:
            work.wait()
        if self.received is not None:
            self.destination.copy_(self.received)
        self.done = True
        self.works = self.sent = self.received = self.destination = None


class DirectedTransport:
    def __init__(self, policy, cfg, torch, dist):
        if (cfg.world_size != 4 or not cfg.split_batch
                or not cfg.do_classifier_free_guidance
                or cfg.n_device_per_batch != 2
                or cfg.warmup_steps != policy.warmup_steps):
            raise ValueError('Directional beta requires matched CFG2 x spatial2')
        if cfg.batch_idx() != cfg.rank // 2 or cfg.split_idx() != cfg.rank % 2:
            raise ValueError('Unexpected physical/spatial/CFG rank mapping')
        self.policy, self.cfg = policy, cfg
        self.torch, self.dist = torch, dist
        self.profiling = False
        self.timesteps = policy.timesteps
        self.reset_stats()

    def reset_stats(self):
        self.stats = dict(eligible_send_bytes=0, eligible_receive_bytes=0,
                          sent_bytes=0, received_bytes=0,
                          sent_messages=0, received_messages=0,
                          skipped_sends=0, skipped_receives=0, per_step={})

    def enqueue(self, module, tensor):
        cfg, manager = self.cfg, module.comm_manager
        if manager.handles[module.idx] is not None:
            raise RuntimeError('Consume previous KV work before overwriting a slot')
        plan = self.policy.enqueue_plan(module.counter, module.pair_layer, cfg.rank)
        nbytes = tensor.numel() * tensor.element_size()
        eligible = cfg.warmup_steps < module.counter < len(self.timesteps)-2
        if self.profiling and eligible:
            row = self.stats['per_step'].setdefault(str(module.counter),
                dict(sent_bytes=0, received_bytes=0, skipped_sends=0, skipped_receives=0))
            self.stats['eligible_send_bytes'] += nbytes
            self.stats['eligible_receive_bytes'] += nbytes
            for action, count, byte_key in [('send', 'sent_messages', 'sent_bytes'),
                                             ('receive', 'received_messages', 'received_bytes')]:
                if plan[action]:
                    self.stats[count] += 1
                    self.stats[byte_key] += nbytes
                    row[byte_key] += nbytes
                else:
                    key = 'skipped_sends' if action == 'send' else 'skipped_receives'
                    self.stats[key] += 1
                    row[key] += 1
        if not plan['send'] and not plan['receive']:
            return
        # Snapshot the sender; the caller and scratch allocators may reuse tensor.
        sent = tensor.detach().clone().contiguous() if plan['send'] else None
        received = self.torch.empty_like(tensor) if plan['receive'] else None
        destination = module.buffer_list[plan['source']] if plan['receive'] else None
        ops = []
        # Global direction order also matches the peer's batch order: 0->1, 1->0.
        for source in (0, 1):
            if source == cfg.split_idx() and sent is not None:
                ops.append(self.dist.P2POp(self.dist.isend, sent,
                           plan['peer_global_rank'], group=cfg.batch_group))
            elif source != cfg.split_idx() and received is not None:
                ops.append(self.dist.P2POp(self.dist.irecv, received,
                           plan['peer_global_rank'], group=cfg.batch_group))
        works = self.dist.batch_isend_irecv(ops)
        manager.handles[module.idx] = PendingKV(works, sent, received, destination)


def install_directed_transport(Attention, unet, cfg, policy, torch, dist):
    """Patch only async self-attention enqueues, before wrapping the native UNet.

    Synchronous warmup/final all-gathers retain the original implementation.
    Non-KV manager entries and dtype streams retain their existing transport.
    Each process installs once. No extra process group or CUDA stream is used.
    """
    if getattr(Attention, '_pair_transport_installed', False):
        raise RuntimeError('Install the directional adapter only once per worker')
    names = [name for name, module in unet.named_modules()
             if name.split('.')[-1] == 'attn1' and 'temporal_transformer_blocks' not in name
             and all(hasattr(module, key) for key in ('to_q', 'to_k', 'to_v'))]
    if names != policy.layers:
        raise ValueError('Training and inference self-attention order differ')
    modules = dict(unet.named_modules())
    layers = {id(modules[name]): i for i, name in enumerate(names)}
    if getattr(cfg, 'kv_backend', 'p2p') in ('matched_p2p','spatial_allgather'):
        from spatial_group_transport import SpatialGroupTransport
        gate = SpatialGroupTransport(policy, cfg, torch, dist)
    elif getattr(cfg, 'kv_backend', 'p2p') == 'allgather':
        if cfg.world_size != 4 or cfg.directed_packet_bytes <= 0:
            raise ValueError('Matched gather backend requires CFG2 x spatial2 and frozen packets')
        from gated_allgather_transport import GatedAllGatherTransport
        gate = GatedAllGatherTransport(policy, cfg, torch, dist)
    elif cfg.world_size == 8:
        from multi_peer_transport import MultiPeerTransport
        gate = MultiPeerTransport(policy, cfg, torch, dist)
    elif cfg.world_size == 4:
        from directed_singlecopy_transport import SingleCopyPackedTransport
        from directed_earlyflush_transport import EarlyFlushTransport
        from directed_packed_transport import PackedDirectedTransport
        cls = DirectedTransport
        if cfg.directed_packet_bytes:
            cls = (EarlyFlushTransport if cfg.directed_max_span else
                   SingleCopyPackedTransport if cfg.directed_single_copy else PackedDirectedTransport)
        gate = cls(policy, cfg, torch, dist)
    else: raise ValueError('Unsupported spatial topology')
    original_init, original_forward = Attention.__init__, Attention._forward

    def init(self, module, config):
        original_init(self, module, config)
        self.pair_layer = layers[id(module)]

    def forward(self, hidden_states, scale=1.0):
        if hasattr(gate, 'observe_forward'):
            gate.observe_forward(self.pair_layer, self.counter)
        if hasattr(gate, 'observe_buffer') and (self.counter <= cfg.warmup_steps or cfg.mode=='full_sync'):
            gate.observe_buffer(self)
        manager = self.comm_manager
        if (manager is None or self.idx is None or self.buffer_list is None
                or self.distri_config.mode == 'full_sync'
                or self.counter <= cfg.warmup_steps):
            return original_forward(self, hidden_states, scale=scale)
        if self.distri_config.mode != 'corrected_async_gn':
            raise ValueError('Unsupported async mode for directed KV transport')
        if getattr(cfg, 'total_calls', None) != len(policy.timesteps):
            raise ValueError('Require the pinned training/inference call schedule')
        enqueue = manager.enqueue

        def intercept(idx, tensor):
            if idx != self.idx:
                raise RuntimeError('Unexpected nested enqueue')
            gate.enqueue(self, tensor)

        manager.enqueue = intercept
        try:
            return original_forward(self, hidden_states, scale=scale)
        finally:
            manager.enqueue = enqueue

    Attention.__init__, Attention._forward = init, forward
    Attention._pair_transport_installed = True
    return gate
