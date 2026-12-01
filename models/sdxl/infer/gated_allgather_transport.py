"""Matched directional caches with symmetric two-rank all-gather transport.

Both ranks derive the same packet boundary from frozen per-direction masks.
A collective is omitted only when neither direction is needed. For unequal
outgoing lengths, pad to max(send_numel, recv_numel) on both endpoints and
scatter only the requested peer prefix. Padding is explicitly zero-filled.
No host/GPU negotiation or one-sided collective skipping is permitted.
"""
from directed_packed_transport import Packet
from directed_singlecopy_transport import SingleCopyPacket
from directed_earlyflush_transport import EarlyFlushTransport


class GatedGatherPacket(SingleCopyPacket):
    def __init__(self, owner, step, dtype, first_layer=None):
        # Allocate the final padded send buffer at packet creation: no second
        # concatenation/copy is introduced when the packet becomes ready.
        Packet.__init__(self, owner, step, dtype, first_layer)
        self.spec = owner.packet_spec(step, first_layer)
        if self.spec['dtype'] != dtype:
            raise RuntimeError('Planned gather packet dtype mismatch')
        self.send_offset = 0
        self.padded_numel = max(self.spec['send_numel'], self.spec['recv_numel'])
        if self.padded_numel <= 0:
            raise RuntimeError('Empty collective packet')
        self.sent = owner.torch.empty(self.padded_numel, device=self.spec['device'], dtype=dtype)
        if self.spec['send_numel'] < self.padded_numel:
            self.sent.narrow(0, self.spec['send_numel'], self.padded_numel-self.spec['send_numel']).zero_()
        self.outputs = None

    def prepare_buffers(self):
        if (self.layers != self.spec['layers'] or self.send_offset != self.spec['send_numel']
                or sum(d.numel() for d in self.destinations) != self.spec['recv_numel']):
            raise RuntimeError('Gather packet differs from frozen directional plan')
        self.received = self.owner.torch.empty(self.padded_numel, device=self.spec['device'], dtype=self.dtype)
        self.outputs = [None, None]
        local = self.owner.cfg.split_idx()
        self.outputs[local] = self.sent
        self.outputs[1-local] = self.received

    def submit(self):
        if self.works is not None:
            raise RuntimeError('Gather packet submitted twice')
        self.prepare_buffers()
        o = self.owner
        work = o.dist.all_gather(self.outputs, self.sent, group=o.cfg.batch_group, async_op=True)
        self.works = [work]
        if o.profiling:
            o.stats['packet_batches'] += 1
            o.stats['sent_packets'] += int(self.spec['send_numel'] > 0)
            o.stats['received_packets'] += int(self.spec['recv_numel'] > 0)
            o.stats['max_packet_bytes'] = max(o.stats['max_packet_bytes'], self.send_bytes, self.recv_bytes)
            o.stats['packet_layout'].append(dict(step=self.step, layers=self.layers[:], send_bytes=self.send_bytes, receive_bytes=self.recv_bytes))
            size = self.sent.element_size()
            o.stats['collective_calls'] += 1
            o.stats['collective_input_bytes'] += self.padded_numel * size
            o.stats['collective_padding_input_bytes'] += (self.padded_numel-self.spec['send_numel']) * size
            o.stats['collective_remote_output_bytes'] += self.padded_numel * size

    def wait(self):
        super().wait()
        self.outputs = None


class GatedAllGatherTransport(EarlyFlushTransport):
    packet_type = GatedGatherPacket

    def reset_stats(self):
        super().reset_stats()
        self.stats.update(backend='symmetric_two_rank_gated_allgather',collective_calls=0,
            collective_input_bytes=0,collective_padding_input_bytes=0,collective_remote_output_bytes=0,
            byte_metric='logical direction bytes vs padded collective input; not NIC measurements')
