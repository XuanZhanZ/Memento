"""Exact per-rank byte packages; gather-only transport, with explicit tail flush.

Packages are application/NCCL payloads, not Ethernet MTUs. Oversized tensors
are split, sparse holes are omitted, and dtype streams remain independent.
"""


class SegmentGather:
    def __init__(self, work, received, destinations, segments):
        self.work, self.received, self.destinations = work, received, destinations
        self.segments = tuple(segments)
        self.done = False

    def wait(self):
        if self.done:
            return
        self.work.wait()
        for destination, payload in zip(self.destinations, self.received):
            offset = 0
            for _, start, end in self.segments:
                count = end - start
                destination[start:end].copy_(payload[offset:offset + count])
                offset += count
        self.done = True
        self.work = self.received = self.destinations = self.segments = None


class GatherGroup:
    def __init__(self):
        self.parts = []

    def wait(self):
        for part in self.parts:
            part.wait()
        self.parts.clear()


def split_interval(start, end, capacity, occupied=0):
    """Yield (start, end, package_full), including splitting one long tensor."""
    assert capacity > 0 and 0 <= occupied < capacity and start < end
    while start < end:
        stop = min(end, start + capacity - occupied)
        occupied += stop - start
        yield start, stop, occupied == capacity
        start = stop
        if occupied == capacity:
            occupied = 0


def packet_manager_class(Base, torch, dist):
    class PacketManager(Base):
        def __init__(self, cfg):
            super().__init__(cfg)
            self.segments, self.queued_elements = [], 0
            self.last_index = None

        def enqueue(self, idx, tensor):
            if self.last_index is not None and idx <= self.last_index:
                self.communicate()
            self.last_index = idx
            local = self.buffer_list[self.distri_config.split_idx()]
            local[self.starts[idx]:self.ends[idx]].copy_(tensor.flatten())
            assert self.handles[idx] is None, 'Old gather must be consumed before overwriting a slot'
            self.handles[idx] = GatherGroup()
            capacity_bytes = self.distri_config.packet_bytes
            if getattr(self.distri_config, 'packet_mode', 'bytes') == 'threshold':
                self.segments.append((idx, self.starts[idx], self.ends[idx]))
                self.queued_elements += self.ends[idx] - self.starts[idx]
                self.idx_queue.append(idx)
                if self.queued_elements >= self.distri_config.packet_elements:
                    self.communicate()
            elif capacity_bytes:
                capacity = capacity_bytes // tensor.element_size()
                for start, end, full in split_interval(self.starts[idx], self.ends[idx], capacity, self.queued_elements):
                    self.segments.append((idx, start, end))
                    self.queued_elements += end - start
                    if idx not in self.idx_queue:
                        self.idx_queue.append(idx)
                    if full:
                        self.communicate()
            else:
                self.segments.append((idx, self.starts[idx], self.ends[idx]))
                self.queued_elements += self.ends[idx] - self.starts[idx]
                self.idx_queue.append(idx)
                if len(self.idx_queue) >= self.distri_config.comm_checkpoint:
                    self.communicate()

        def communicate(self):
            if not self.segments:
                return
            cfg = self.distri_config
            local = self.buffer_list[cfg.split_idx()]
            payload = torch.cat([local[start:end] for _, start, end in self.segments])
            received = [torch.empty_like(payload) for _ in range(cfg.n_device_per_batch)]
            work = dist.all_gather(received, payload, group=cfg.batch_group, async_op=True)
            pending = SegmentGather(work, received, self.buffer_list, self.segments)
            for idx in self.idx_queue:
                self.handles[idx].parts.append(pending)
            self.segments, self.idx_queue, self.queued_elements = [], [], 0

        def flush_tail(self):
            self.communicate()
            self.last_index = None

    return PacketManager


def install_tail_flush(UNet):
    """Submit every step's tail before next-step consumers; never wait here."""
    original = UNet.forward
    def forward(self, *args, **kwargs):
        result = original(self, *args, **kwargs)
        manager = self.comm_manager
        if manager is not None and manager.buffer_list is not None:
            if hasattr(manager, 'flush_tail'):
                manager.flush_tail()
            else:
                for inner in manager.managers.values():
                    inner.flush_tail()
        return result
    UNet.forward = forward
