"""Exact-size packet snapshots: copy KV once directly into its send buffer.

Packet boundaries, send/receive order, consumer waits and receive scatter match
the cat-based control. No shared buffer reuse is introduced. Each packet owns
its allocation until all asynchronous works complete. Warmup records metadata
only, never retains KV payloads. This is not zero-copy communication.
"""
from directed_packed_transport import Packet, PackedDirectedTransport


class SingleCopyPacket(Packet):
    def __init__(self, owner, step, dtype, first_layer=None):
        super().__init__(owner, step, dtype, first_layer)
        spec = owner.packet_spec(step, first_layer)
        if spec['dtype'] != dtype:
            raise RuntimeError('Planned packet dtype mismatch')
        self.spec = spec
        self.send_offset = 0
        self.sent = (owner.torch.empty(spec['send_numel'], device=spec['device'], dtype=dtype)
                     if spec['send_numel'] else None)

    def add_send(self, tensor):
        count = tensor.numel()
        if self.sent is None or self.send_offset + count > self.sent.numel():
            raise RuntimeError('Packet send allocation overflow')
        # Supported attention KV is contiguous: flatten must not hide a copy.
        if not tensor.is_contiguous():
            raise RuntimeError('Single-copy path requires contiguous KV')
        self.sent.narrow(0, self.send_offset, count).copy_(tensor.detach().view(-1))
        self.send_offset += count

    def prepare_buffers(self):
        if (self.layers != self.spec['layers'] or
                self.send_offset != self.spec['send_numel'] or
                sum(d.numel() for d in self.destinations) != self.spec['recv_numel']):
            raise RuntimeError('Actual packet differs from frozen metadata plan')
        count = self.spec['recv_numel']
        self.received = (self.owner.torch.empty(count, device=self.spec['device'], dtype=self.dtype)
                         if count else None)


class SingleCopyPackedTransport(PackedDirectedTransport):
    packet_type = SingleCopyPacket

    def __init__(self, *args, **kwargs):
        self.layer_metadata = {}
        self.packet_specs = {}
        super().__init__(*args, **kwargs)

    def observe_buffer(self, module):
        if module.buffer_list is None:
            return
        t = module.buffer_list[0]
        metadata = (t.numel(), t.element_size(), t.dtype, t.device)
        prior = self.layer_metadata.get(module.pair_layer)
        if prior is not None and prior != metadata:
            raise RuntimeError('KV metadata changed between warmup generations')
        self.layer_metadata[module.pair_layer] = metadata

    def packet_spec(self, step, first_layer):
        if step not in self.packet_specs:
            if sorted(self.layer_metadata) != list(range(len(self.policy.layers))):
                raise RuntimeError('Incomplete warmup KV metadata')
            specs, pending = {}, None
            for layer in self.execution_order:
                plan = self.policy.enqueue_plan(step, layer, self.cfg.rank)
                if not (plan['send'] or plan['receive']):
                    continue
                n, element_size, dtype, device = self.layer_metadata[layer]
                if pending is not None and pending['dtype'] != dtype:
                    specs[pending['layers'][0]] = pending
                    pending = None
                if pending is None:
                    pending = dict(layers=[], send_numel=0, recv_numel=0,
                                   dtype=dtype, device=device)
                if pending['device'] != device:
                    raise RuntimeError('Packet cannot span devices')
                pending['layers'].append(layer)
                pending['send_numel'] += n if plan['send'] else 0
                pending['recv_numel'] += n if plan['receive'] else 0
                if max(pending['send_numel'], pending['recv_numel']) * element_size >= self.packet_bytes:
                    specs[pending['layers'][0]] = pending
                    pending = None
            if pending is not None:
                specs[pending['layers'][0]] = pending
            self.packet_specs[step] = specs
        return self.packet_specs[step][first_layer]

    def reset_stats(self):
        super().reset_stats()
        self.stats['sender_snapshot_mode'] = 'direct_copy_into_exact_packet_no_cat'

    def enqueue(self, module, tensor):
        expected = self.layer_metadata.get(module.pair_layer)
        if expected != (tensor.numel(), tensor.element_size(), tensor.dtype, tensor.device):
            raise RuntimeError('Runtime KV differs from warmup metadata')
        super().enqueue(module, tensor)
