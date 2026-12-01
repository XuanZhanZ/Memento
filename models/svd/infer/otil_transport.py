"""Independent OTIL feature-transport interpretation, not author source.

Each spatial attention KV or convolution halo has its own cosine/polling state.
GN moments remain full. Header indices are int32, counted separately from data.
"""
import math
import torch
from torch import distributed as dist
from geometry import attention_grid, block_map, quota


class TileCodec:
    def __init__(self, shape, kind, cfg, device):
        self.shape, self.kind = tuple(shape), kind
        if kind == 'attn':
            self.h, self.w = attention_grid(shape[1], cfg.height, cfg.width,
                                           cfg.n_device_per_batch, cfg.spatial_axis)
            self.features = shape[0] * shape[2]
        elif kind == 'conv2d':
            self.h, self.w = shape[-2:]
            self.features = math.prod(shape[:-2])
        else:
            raise ValueError(kind)
        mapping, bh, bw = block_map(self.h, self.w, cfg.tile_size)
        self.positions = torch.tensor(mapping, dtype=torch.long, device=device)
        self.blocks, self.pixels = self.positions.shape
        self.has_padding = any(-1 in r for r in mapping)
        self.valid = self.positions >= 0
        self.safe_positions = self.positions.clamp_min(0)
        self.k = quota(self.blocks, cfg.fraction)
        self.available = torch.ones(self.blocks, dtype=torch.bool, device=device)
        self.remaining = self.blocks
        self.cycles = 0

    def reset(self):
        self.available.fill_(True)
        self.remaining, self.cycles = self.blocks, 0

    def tiles(self, tensor, ids=None):
        positions = self.safe_positions if ids is None else self.safe_positions[ids]
        count = positions.shape[0]
        if self.kind == 'attn':
            b, _, c = self.shape
            values = tensor[:, positions.flatten(), :].view(b, count, self.pixels, c)
            values = values.permute(1, 0, 3, 2).reshape(count, self.features, self.pixels)
        else:
            values = tensor.reshape(self.features, -1)[:, positions.flatten()]
            values = values.view(self.features, count, self.pixels).permute(1, 0, 2)
        if self.has_padding:
            valid = self.valid if ids is None else self.valid[ids]
            values = values * valid[:, None, :]
        return values.contiguous()

    def select(self, current, previous):
        if self.remaining == 0:
            self.available.fill_(True)
            self.remaining = self.blocks
            self.cycles += 1
        a, b = self.tiles(current).flatten(1).float(), self.tiles(previous).flatten(1).float()
        an, bn = torch.linalg.vector_norm(a, dim=1), torch.linalg.vector_norm(b, dim=1)
        cosine = (a*b).sum(1) / (an*bn).clamp_min(1e-12)
        cosine = torch.where((an == 0) & (bn == 0), torch.ones_like(cosine), cosine)
        scores = (1-cosine.clamp(-1, 1)).masked_fill(~self.available, -torch.inf)
        count = min(self.k, self.remaining)
        # Stable ties make zero-change blocks reproducible, independently per GPU.
        ids = torch.argsort(scores, descending=True, stable=True)[:count]
        self.available[ids] = False
        self.remaining -= count
        return ids

    def scatter(self, destination, values, ids):
        ids = ids.long()
        positions = self.safe_positions[ids].flatten()
        if self.kind == 'attn':
            b, _, c = self.shape
            values = values.view(ids.numel(), b, c, self.pixels).permute(1, 0, 3, 2)
            values = values.reshape(b, -1, c)
            if self.has_padding:
                valid = self.valid[ids].flatten()
                positions, values = positions[valid], values[:, valid, :]
            destination.index_copy_(1, positions, values)
        else:
            values = values.view(ids.numel(), self.features, self.pixels).permute(1, 0, 2)
            values = values.reshape(self.features, -1)
            if self.has_padding:
                valid = self.valid[ids].flatten()
                positions, values = positions[valid], values[:, valid]
            destination.view(self.features, -1).index_copy_(1, positions, values)


class PendingTiles:
    def __init__(self, value_work, index_work, values, indices, destinations, plans, starts, ends, shapes, inputs):
        self.value_work, self.index_work = value_work, index_work
        self.values, self.indices, self.destinations = values, indices, destinations
        self.plans, self.starts, self.ends, self.shapes = plans, starts, ends, shapes
        self.done = False
        self.inputs = inputs

    def wait(self):
        if self.done:
            return
        self.value_work.wait()
        if self.index_work is not None:
            self.index_work.wait()
        for rank, (flat, received) in enumerate(zip(self.destinations, self.values)):
            voff, ioff = 0, 0
            for idx, codec, count, nindices in self.plans:
                destination = flat[self.starts[idx]:self.ends[idx]].view(self.shapes[idx])
                data = received[voff:voff+count]
                if codec is None:
                    destination.copy_(data.view(self.shapes[idx]))
                else:
                    ids = self.indices[rank][ioff:ioff+nindices]
                    codec.scatter(destination, data, ids)
                voff += count
                ioff += nindices
        self.done = True
        self.value_work = self.index_work = self.values = self.indices = self.destinations = None
        self.plans = self.starts = self.ends = self.shapes = None
        self.inputs = None


def manager_class(Base):
    class OtilManager(Base):
        def __init__(self, cfg):
            super().__init__(cfg)
            self.kinds, self.codecs, self.queued = [], {}, []
            self.reset_stats()

        def reset_stats(self):
            self.stats = dict(full_local_bytes=0, sent_value_bytes=0, sent_index_bytes=0,
                              queued_tensors=0, value_collectives=0, index_collectives=0,
                              selected_blocks=0, possible_blocks=0)

        def reset_polling(self):
            assert not self.queued
            for codec in self.codecs.values():
                codec.reset()

        def register_tensor(self, shape, torch_dtype, layer_type=None):
            idx = super().register_tensor(shape, torch_dtype, layer_type)
            self.kinds.append(layer_type)
            return idx

        def enqueue(self, idx, tensor):
            cfg = self.distri_config
            assert self.handles[idx] is None, 'Previous payload was not consumed'
            if self.queued and idx <= self.queued[-1][0]:
                self.communicate()
            previous = self.buffer_list[cfg.split_idx()][self.starts[idx]:self.ends[idx]].view(self.shapes[idx])
            kind = self.kinds[idx]
            if kind in ('attn', 'conv2d'):
                if idx not in self.codecs:
                    self.codecs[idx] = TileCodec(self.shapes[idx], kind, cfg, tensor.device)
                codec = self.codecs[idx]
                ids = codec.select(tensor, previous)
                values = codec.tiles(tensor, ids).flatten()
                ids = ids.to(torch.int32)
                self.stats['selected_blocks'] += ids.numel()
                self.stats['possible_blocks'] += codec.blocks
            else:
                codec, ids, values = None, None, tensor.flatten().clone()
            previous.copy_(tensor)
            self.queued.append((idx, codec, values, ids))
            self.stats['full_local_bytes'] += tensor.numel() * tensor.element_size()
            self.stats['queued_tensors'] += 1
            if len(self.queued) >= cfg.comm_checkpoint:
                self.communicate()

        def communicate(self):
            if not self.queued:
                return
            cfg = self.distri_config
            payload = torch.cat([row[2] for row in self.queued])
            ids = [row[3] for row in self.queued if row[3] is not None]
            index_payload = torch.cat(ids) if ids else None
            received = [torch.empty_like(payload) for _ in range(cfg.n_device_per_batch)]
            value_work = dist.all_gather(received, payload, group=cfg.batch_group, async_op=True)
            index_work, received_indices = None, None
            if index_payload is not None:
                received_indices = [torch.empty_like(index_payload) for _ in range(cfg.n_device_per_batch)]
                index_work = dist.all_gather(received_indices, index_payload, group=cfg.batch_group, async_op=True)
                self.stats['sent_index_bytes'] += index_payload.numel() * index_payload.element_size()
                self.stats['index_collectives'] += 1
            self.stats['sent_value_bytes'] += payload.numel() * payload.element_size()
            self.stats['value_collectives'] += 1
            plans = [(i, codec, v.numel(), ind.numel() if ind is not None else 0)
                     for i, codec, v, ind in self.queued]
            pending = PendingTiles(value_work, index_work, received, received_indices,
                                   self.buffer_list, plans, self.starts, self.ends, self.shapes,
                                   (payload, index_payload))
            for idx, *_ in self.queued:
                self.handles[idx] = pending
            self.queued = []

        def clear(self):
            self.communicate()
            super().clear()

    return OtilManager
