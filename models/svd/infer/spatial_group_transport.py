"""Shared deterministic packet frames for CFG2 x spatial2/4 P2P and gather.

No Torch import or device initialization at module import. All ranks compute
the same frames from frozen geometry and directional masks. Gather sends the
union required from each source, pads all inputs to the same size, and updates
only requested destination caches. P2P packs each directed edge separately.
Their logical cache updates and frames match; padding/copy counts can differ.
"""


def make_frames(order, metadata, refresh, spatial, budget, span, large):
    frames, current = [], None

    def close(reason):
        nonlocal current
        if current is not None:
            current['reason'] = reason
            frames.append(current)
            current = None

    for position, layer in enumerate(order):
        mask = [[s != d and bool(refresh(layer, d, s)) for s in range(spatial)]
                for d in range(spatial)]
        if not any(any(row) for row in mask):
            continue
        n, size, dtype, device = metadata[layer]
        big = n * size >= large
        if current is not None and (big or current['dtype'] != dtype or
                current['device'] != device or position-current['first_position']+1 > span):
            close('before_large' if big else 'dtype_device_or_span')
        if current is None:
            current = dict(layers=[], masks={}, dtype=dtype, device=device,
                           first_position=position, last_position=position,
                           source_offsets=[{} for _ in range(spatial)],
                           edge_offsets={(d, s): {} for d in range(spatial)
                                         for s in range(spatial) if d != s},
                           source_numel=[0]*spatial,
                           edge_numel={(d, s): 0 for d in range(spatial)
                                       for s in range(spatial) if d != s})
        current['layers'].append(layer)
        current['masks'][layer] = mask
        current['last_position'] = position
        for s in range(spatial):
            if any(mask[d][s] for d in range(spatial)):
                current['source_offsets'][s][layer] = current['source_numel'][s]
                current['source_numel'][s] += n
            for d in range(spatial):
                if mask[d][s]:
                    edge = (d, s)
                    current['edge_offsets'][edge][layer] = current['edge_numel'][edge]
                    current['edge_numel'][edge] += n
        if big:
            close('large')
        elif max(current['source_numel'])*size >= budget:
            close('bytes')
    close('tail')
    return frames


class GroupPacket:
    def __init__(self, owner, step, spec):
        self.owner, self.step, self.spec = owner, step, spec
        self.done, self.works = False, None
        self.layers, self.destinations = [], []
        self.inputs, self.outputs = {}, {}
        o, local, count = owner, owner.local, owner.spatial
        dtype, device = spec['dtype'], spec['device']
        self.padded_numel = max(spec['source_numel'])
        if o.backend == 'spatial_allgather':
            # Every byte of padding is initialized before the async collective.
            self.inputs[local] = o.torch.empty(self.padded_numel, device=device, dtype=dtype)
            used = spec['source_numel'][local]
            if used < self.padded_numel:
                self.inputs[local].narrow(0, used, self.padded_numel-used).zero_()
            for s in range(count):
                self.outputs[s] = (self.inputs[local] if s == local else
                    o.torch.empty(self.padded_numel, device=device, dtype=dtype))
        else:
            for peer in range(count):
                if peer == local:
                    continue
                outgoing = spec['edge_numel'][peer, local]
                incoming = spec['edge_numel'][local, peer]
                if outgoing:
                    self.inputs[peer] = o.torch.empty(outgoing, device=device, dtype=dtype)
                if incoming:
                    self.outputs[peer] = o.torch.empty(incoming, device=device, dtype=dtype)

    def add(self, module, tensor):
        o, layer = self.owner, module.pair_layer
        if not tensor.is_contiguous():
            raise RuntimeError('Contiguous KV required; view cannot hide a copy')
        if layer != self.spec['layers'][len(self.layers)]:
            raise RuntimeError('Packet execution order mismatch')
        mask, n = self.spec['masks'][layer], tensor.numel()
        src = tensor.detach().view(-1)
        if o.backend == 'spatial_allgather':
            offset = self.spec['source_offsets'][o.local].get(layer)
            if offset is not None:
                self.inputs[o.local].narrow(0, offset, n).copy_(src)
        else:
            for d in range(o.spatial):
                if mask[d][o.local]:
                    offset = self.spec['edge_offsets'][d, o.local][layer]
                    self.inputs[d].narrow(0, offset, n).copy_(src)
        for s in range(o.spatial):
            if mask[o.local][s]:
                offset = (self.spec['source_offsets'][s][layer] if
                          o.backend == 'spatial_allgather' else
                          self.spec['edge_offsets'][o.local, s][layer])
                self.destinations.append((s, offset, module.buffer_list[s]))
        self.layers.append(layer)

    def submit(self):
        if self.works is not None or self.layers != self.spec['layers']:
            raise RuntimeError('Incomplete or already submitted group frame')
        o = self.owner
        if o.backend == 'spatial_allgather':
            self.works = [o.dist.all_gather([self.outputs[s] for s in range(o.spatial)],
                    self.inputs[o.local], group=o.cfg.batch_group, async_op=True)]
        else:
            ops = []
            # Same global directed-edge ordering at every rank.
            for s in range(o.spatial):
                for d in range(o.spatial):
                    if s == d or not self.spec['edge_numel'][d, s]:
                        continue
                    if s == o.local:
                        ops.append(o.dist.P2POp(o.dist.isend, self.inputs[d],
                            o.branch*o.spatial+d, group=o.cfg.batch_group))
                    elif d == o.local:
                        ops.append(o.dist.P2POp(o.dist.irecv, self.outputs[s],
                            o.branch*o.spatial+s, group=o.cfg.batch_group))
            self.works = o.dist.batch_isend_irecv(ops) if ops else []
        if o.profiling:
            stats = o.stats
            stats['packet_batches'] += 1
            stats['sent_packets'] += sum(self.spec['edge_numel'][d, o.local] > 0
                                         for d in range(o.spatial) if d != o.local)
            stats['packet_layout'].append(dict(step=self.step,layers=self.layers[:],
                source_numel=self.spec['source_numel'][:],
                reason=self.spec['reason']))
            if o.backend == 'spatial_allgather':
                size = self.inputs[o.local].element_size()
                stats['collective_calls'] += 1
                stats['collective_input_bytes'] += self.padded_numel*size
                stats['collective_padding_input_bytes'] += (
                    self.padded_numel-self.spec['source_numel'][o.local])*size
                stats['collective_remote_output_bytes'] += (
                    o.spatial-1)*self.padded_numel*size

    def wait(self):
        if self.done:
            return
        if self.works is None:
            raise RuntimeError('Consumer reached an unsubmitted group packet')
        for work in self.works:
            work.wait()
        for source, offset, destination in self.destinations:
            destination.copy_(self.outputs[source].narrow(
                0, offset, destination.numel()).view_as(destination))
        self.done = True
        self.works = None
        self.inputs, self.outputs, self.destinations = {}, {}, []


class SpatialGroupTransport:
    def __init__(self, policy, cfg, torch, dist):
        self.policy, self.cfg, self.torch, self.dist = policy, cfg, torch, dist
        self.spatial = cfg.n_device_per_batch
        self.branch, self.local = divmod(cfg.rank, self.spatial)
        if (self.spatial not in (2, 4) or cfg.world_size != 2*self.spatial or
                (cfg.batch_idx(), cfg.split_idx()) != (self.branch, self.local) or
                not cfg.split_batch or not cfg.do_classifier_free_guidance or
                cfg.warmup_steps != policy.warmup_steps):
            raise ValueError('Require matched CFG2 x spatial2/4 mapping')
        self.backend = cfg.kv_backend
        if self.backend not in ('matched_p2p', 'spatial_allgather'):
            raise ValueError('Unknown group transport backend')
        self.timesteps = policy.timesteps
        self.pending, self.profiling = None, False
        self.execution_order, self.warmup_order = [], []
        self.observed_counter = self.last_step = self.last_layer = None
        self.layer_metadata, self.plans = {}, {}
        self.reset_stats()

    # Reuse only metadata/order observation; not the two-rank planner.
    from directed_packed_transport import PackedDirectedTransport as _Order
    observe_forward = _Order.observe_forward
    from directed_singlecopy_transport import SingleCopyPackedTransport as _Geometry
    observe_buffer = _Geometry.observe_buffer

    def reset_stats(self):
        if self.pending is not None:
            raise RuntimeError('Reset before pending packet submission')
        self.stats = dict(backend=self.backend, eligible_send_bytes=0,
            eligible_receive_bytes=0, sent_bytes=0, received_bytes=0,
            sent_messages=0, received_messages=0, skipped_sends=0,
            skipped_receives=0, packet_batches=0, sent_packets=0,
            collective_calls=0, collective_input_bytes=0,
            collective_padding_input_bytes=0, collective_remote_output_bytes=0,
            packet_layout=[], execution_layer_order=[])

    def frames(self, step):
        if step not in self.plans:
            if sorted(self.layer_metadata) != list(range(len(self.policy.layers))):
                raise RuntimeError('Incomplete synchronous geometry')
            active = self.cfg.warmup_steps < step < len(self.timesteps)-2
            frames = make_frames(self.execution_order,self.layer_metadata,
                lambda l,d,s: active and self.policy.refresh(
                    step+1,l,self.branch,d,s), self.spatial,
                self.cfg.directed_packet_bytes, self.cfg.directed_max_span,
                self.cfg.directed_large_bytes)
            self.plans[step] = {l: f for f in frames for l in f['layers']}
        return self.plans[step]

    def enqueue(self, module, tensor):
        layer, step, manager = module.pair_layer, module.counter, module.comm_manager
        if manager.handles[module.idx] is not None:
            raise RuntimeError('Consume old group work before slot overwrite')
        expected = (tensor.numel(),tensor.element_size(),tensor.dtype,tensor.device)
        if self.layer_metadata.get(layer) != expected:
            raise RuntimeError('Runtime KV geometry differs from warmup')
        if not self.execution_order:
            raise RuntimeError('Missing execution order')
        position = self.execution_order.index(layer)
        if position == 0:
            if self.pending is not None:
                raise RuntimeError('Pending group frame crossed producer step')
        elif self.last_step != step or self.last_layer != self.execution_order[position-1]:
            raise RuntimeError('Unexpected execution order')
        self.last_step, self.last_layer = step, layer
        spec = self.frames(step).get(layer)
        if self.profiling and self.cfg.warmup_steps < step < len(self.timesteps)-2:
            nbytes = tensor.numel()*tensor.element_size()
            for peer in range(self.spatial):
                if peer == self.local:
                    continue
                self.stats['eligible_send_bytes'] += nbytes
                self.stats['eligible_receive_bytes'] += nbytes
                send = self.policy.refresh(step+1,layer,self.branch,peer,self.local)
                recv = self.policy.refresh(step+1,layer,self.branch,self.local,peer)
                for needed, count, byte, skipped in [
                    (send,'sent_messages','sent_bytes','skipped_sends'),
                    (recv,'received_messages','received_bytes','skipped_receives')]:
                    if needed:
                        self.stats[count] += 1
                        self.stats[byte] += nbytes
                    else:
                        self.stats[skipped] += 1
        if spec is not None:
            if self.pending is None:
                if layer != spec['layers'][0]:
                    raise RuntimeError('Group frame did not begin at its first member')
                self.pending = GroupPacket(self,step,spec)
            self.pending.add(module,tensor)
            manager.handles[module.idx] = self.pending
            if layer == spec['layers'][-1]:
                self.pending.submit()
                self.pending = None
        if position == len(self.execution_order)-1 and self.pending is not None:
            raise RuntimeError('Unflushed group tail')
