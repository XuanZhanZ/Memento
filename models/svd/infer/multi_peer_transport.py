"""CFG2 x spatial4: compose three independent, matched peer transports.

Each unordered spatial pair retains the audited two-endpoint packet planner.
The virtual two-rank coordinates are translated to actual global ranks only
at P2POp construction. No subgroup or collective is skipped asymmetrically.
"""
from types import SimpleNamespace


class Slots:
    def __init__(self):
        self.values = {}

    def __getitem__(self, index):
        value = self.values.get(index)
        return None if value is not None and value.done else value

    def __setitem__(self, index, value):
        self.values[index] = value


class PendingPeers:
    def __init__(self, handles):
        self.handles = handles
        self.done = False

    def wait(self):
        if not self.done:
            for handle in self.handles:
                handle.wait()
            self.handles = []
            self.done = True


class PeerDist:
    def __init__(self, dist, peer):
        self.dist, self.peer = dist, peer

    def __getattr__(self, name):
        return getattr(self.dist, name)

    def P2POp(self, op, tensor, virtual_peer, group):
        return self.dist.P2POp(op, tensor, self.peer, group=group)


class PeerPolicy:
    def __init__(self, policy, cfg, spatial_rank, peer):
        self.real = policy
        self.layers, self.timesteps = policy.layers, policy.timesteps
        self.warmup_steps = policy.warmup_steps
        self.cfg_branch, self.spatial_rank, self.peer = cfg, spatial_rank, peer

    def enqueue_plan(self, producer_step, layer, virtual_rank):
        target = producer_step + 1
        active = producer_step > self.warmup_steps and target < len(self.timesteps)-1
        rank = int(self.spatial_rank > self.peer)
        return dict(source=1-rank, peer_global_rank=self.cfg_branch*2+1-rank,
                    send=active and self.real.refresh(target, layer, self.cfg_branch,
                                                       self.peer, self.spatial_rank),
                    receive=active and self.real.refresh(target, layer, self.cfg_branch,
                                                          self.spatial_rank, self.peer))


class MultiPeerTransport:
    def __init__(self, policy, cfg, torch, dist):
        from directed_transport import DirectedTransport
        from directed_singlecopy_transport import SingleCopyPackedTransport
        from directed_earlyflush_transport import EarlyFlushTransport
        from directed_packed_transport import PackedDirectedTransport
        if cfg.world_size != 8 or cfg.n_device_per_batch != 4 or not cfg.split_batch:
            raise ValueError('Require CFG2 x spatial4')
        self.cfg, self.timesteps = cfg, policy.timesteps
        self.peers = {}
        branch, spatial = divmod(cfg.rank, 4)
        if (cfg.batch_idx(), cfg.split_idx()) != (branch, spatial):
            raise ValueError('Unexpected CFG/spatial mapping')
        for peer in range(4):
            if peer == spatial:
                continue
            virtual = int(spatial > peer)
            pcfg = SimpleNamespace(**vars(cfg))
            pcfg.world_size, pcfg.n_device_per_batch = 4, 2
            pcfg.rank = branch*2+virtual
            pcfg.batch_idx = lambda b=branch: b
            pcfg.split_idx = lambda v=virtual: v
            ppolicy = PeerPolicy(policy, branch, spatial, peer)
            cls = DirectedTransport
            if cfg.directed_packet_bytes:
                cls = (EarlyFlushTransport if cfg.directed_max_span else
                       SingleCopyPackedTransport if cfg.directed_single_copy else
                       PackedDirectedTransport)
            gate = cls(ppolicy, pcfg, torch, PeerDist(dist, branch*4+peer))
            self.peers[peer] = (gate, SimpleNamespace(handles=Slots()), virtual)

    @property
    def profiling(self):
        return all(g.profiling for g, _, _ in self.peers.values())

    @profiling.setter
    def profiling(self, value):
        for gate, _, _ in self.peers.values():
            gate.profiling = value

    @property
    def stats(self):
        rows = {str(peer): gate.stats for peer, (gate, _, _) in self.peers.items()}
        return dict(per_peer=rows, sent_bytes=sum(v['sent_bytes'] for v in rows.values()),
                    received_bytes=sum(v['received_bytes'] for v in rows.values()),
                    sent_messages=sum(v['sent_messages'] for v in rows.values()),
                    received_messages=sum(v['received_messages'] for v in rows.values()))

    def reset_stats(self):
        for gate, _, _ in self.peers.values():
            gate.reset_stats()

    def observe_forward(self, layer, counter):
        for gate, _, _ in self.peers.values():
            if hasattr(gate, 'observe_forward'):
                gate.observe_forward(layer, counter)

    def observe_buffer(self, module):
        for gate, _, _ in self.peers.values():
            if hasattr(gate, 'observe_buffer'):
                gate.observe_buffer(module)

    def enqueue(self, module, tensor):
        if module.comm_manager.handles[module.idx] is not None:
            raise RuntimeError('Prior peer handles not consumed')
        handles = []
        spatial = self.cfg.split_idx()
        for peer, (gate, manager, virtual) in self.peers.items():
            buffers = ([module.buffer_list[spatial], module.buffer_list[peer]] if virtual == 0
                       else [module.buffer_list[peer], module.buffer_list[spatial]])
            proxy = SimpleNamespace(comm_manager=manager, idx=module.idx,
                                    pair_layer=module.pair_layer, counter=module.counter,
                                    buffer_list=buffers)
            gate.enqueue(proxy, tensor)
            handle = manager.handles[module.idx]
            if handle is not None:
                handles.append(handle)
        if handles:
            module.comm_manager.handles[module.idx] = PendingPeers(handles)
