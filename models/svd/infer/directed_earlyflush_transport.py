"""Deterministic bounded-span aggregation, sent when its last member is ready.

Uses warmup metadata and the fixed directional policy to agree both endpoints'
packet layout. Large layers form singleton packets. Small layers retain byte
aggregation, bounded by execution-position span, including inactive layers.
No wall-clock decision can make peers disagree about packet boundaries.
"""
from directed_singlecopy_transport import SingleCopyPackedTransport


class EarlyFlushTransport(SingleCopyPackedTransport):
    def __init__(self, policy, cfg, torch, dist):
        self.max_span = cfg.directed_max_span
        self.large_bytes = cfg.directed_large_bytes
        if self.max_span < 1 or self.large_bytes < 1:
            raise ValueError('Early flush requires positive limits')
        super().__init__(policy, cfg, torch, dist)

    def packet_spec(self, step, first_layer):
        if step not in self.packet_specs:
            if sorted(self.layer_metadata) != list(range(len(self.policy.layers))):
                raise RuntimeError('Incomplete warmup KV metadata')
            specs, pending = {}, None

            def close(reason):
                nonlocal pending
                if pending is not None:
                    pending['reason'] = reason
                    specs[pending['layers'][0]] = pending
                    pending = None

            for position, layer in enumerate(self.execution_order):
                plan = self.policy.enqueue_plan(step, layer, self.cfg.rank)
                if not (plan['send'] or plan['receive']):
                    continue
                n, size, dtype, device = self.layer_metadata[layer]
                large = n * size >= self.large_bytes
                if pending is not None:
                    if large: close('before_large')
                    elif pending['dtype'] != dtype or pending['device'] != device: close('dtype_device')
                    elif position - pending['first_position'] + 1 > self.max_span: close('span')
                if pending is None:
                    pending = dict(layers=[], send_numel=0, recv_numel=0,
                                   dtype=dtype, device=device, first_position=position,
                                   last_position=position)
                pending['layers'].append(layer)
                pending['last_position'] = position
                pending['send_numel'] += n if plan['send'] else 0
                pending['recv_numel'] += n if plan['receive'] else 0
                if large: close('large_singleton')
                elif max(pending['send_numel'],pending['recv_numel']) * size >= self.packet_bytes: close('bytes')
            close('tail')
            self.packet_specs[step] = specs
        return self.packet_specs[step][first_layer]

    def reset_stats(self):
        super().reset_stats()
        self.stats.update(packet_max_span=self.max_span, large_layer_bytes=self.large_bytes,
                          aggregated_packets=0, singleton_packets=0, max_observed_span=0,
                          flush_reasons={})

    def flush(self):
        if self.pending is not None and self.profiling:
            spec = self.pending.spec
            span = spec['last_position'] - spec['first_position'] + 1
            if span > self.max_span:
                raise RuntimeError('Packet exceeded execution-position span')
            key = 'aggregated_packets' if len(spec['layers']) > 1 else 'singleton_packets'
            self.stats[key] += 1
            self.stats['max_observed_span'] = max(self.stats['max_observed_span'], span)
            reasons = self.stats['flush_reasons']
            reasons[spec['reason']] = reasons.get(spec['reason'],0) + 1
        super().flush()

    def enqueue(self, module, tensor):
        super().enqueue(module, tensor)
        # The immutable schedule already knows that no later layer joins this
        # packet. Do not wait for a later large/dtype-changing/inactive layer.
        if self.pending is not None:
            spec = self.pending.spec
            if len(self.pending.layers) > len(spec['layers']):
                raise RuntimeError('Actual packet exceeded planned membership')
            if self.pending.layers == spec['layers']:
                self.flush()
