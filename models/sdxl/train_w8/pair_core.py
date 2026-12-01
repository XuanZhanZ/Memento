"""Directed KV interpolation reference with CFG2 x attention-spatial4.

Convolution/GN/cross-attention remain replicated within each spatial group.
Self-attention Q/K/V token work is split, with differentiable collectives.
This is a training correctness reference, not an optimized inference backend.
"""
from __future__ import annotations

import math
import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F


class GatherWithBackward(torch.autograd.Function):
    @staticmethod
    def forward(ctx, tensor, group):
        ctx.group = group
        ctx.rank = dist.get_rank(group)
        tensors = [torch.empty_like(tensor) for _ in range(dist.get_world_size(group))]
        dist.all_gather(tensors, tensor.contiguous(), group=group)
        return torch.stack(tensors)

    @staticmethod
    def backward(ctx, gradient):
        # Each destination contributes to the gradient of each source shard.
        combined = gradient.contiguous().clone()
        dist.all_reduce(combined, op=dist.ReduceOp.SUM, group=ctx.group)
        return combined[ctx.rank].contiguous(), None


def differentiable_gather(tensor, group):
    return GatherWithBackward.apply(tensor, group)


def token_slice(tensor, spatial_rank, spatial_size=4):
    if tensor.ndim != 3 or tensor.shape[1] % spatial_size:
        raise ValueError('Expected B x tokens x channels with equally divisible height stripes')
    return tensor.chunk(spatial_size, dim=1)[spatial_rank]


def merge_directed_kv(gathered, destination, fresh_beta):
    """Input [source,current/old,K/V,B,tokens,C], output [K/V,B,global_tokens,C]."""
    if fresh_beta.ndim != 0 and fresh_beta.shape != (gathered.shape[0] - 1,):
        raise ValueError("One distinct beta per remote source required")
    pieces = []
    for source in range(gathered.shape[0]):
        fresh, old = gathered[source].unbind(0)
        if source == destination:
            pieces.append(fresh)
        else:
            b = fresh_beta if fresh_beta.ndim == 0 else fresh_beta[source if source < destination else source - 1]
            mixed = b.float() * fresh.float() + (1 - b.float()) * old.float()
            pieces.append(mixed.to(fresh.dtype))
    return torch.cat(pieces, dim=2)


class PairScores(nn.Module):
    """Each process owns one destination's off-diagonal entries per layer and step."""
    def __init__(self, steps, layers, warmup_steps=1, initial_beta=0.95, device='cpu', spatial_size=4):
        super().__init__()
        if not 1 <= warmup_steps < steps or not 0 < initial_beta < 1:
            raise ValueError('Invalid warmup or initialization')
        self.warmup_steps = warmup_steps
        self.spatial_size = spatial_size
        initial = math.log(initial_beta / (1 - initial_beta))
        self.logits = nn.ParameterList([
            nn.Parameter(torch.full((layers, spatial_size - 1), initial, dtype=torch.float32, device=device),
                         requires_grad=t >= warmup_steps) for t in range(steps)
        ])

    def row(self, step):
        return torch.ones_like(self.logits[step]) if step < self.warmup_steps else self.logits[step].sigmoid()

    def values(self):
        return torch.stack([self.row(t) for t in range(len(self.logits))])


def assemble_export(rows):
    """Rank = cfg * 4 + destination; peer entries use ascending source order."""
    if len(rows) != 8 or any(x.shape != rows[0].shape for x in rows):
        raise ValueError('Eight equally shaped [step,layer,3] rows required')
    steps, layers, peers = rows[0].shape
    if peers != 3:
        raise ValueError('Exactly three remote coefficients per destination required')
    beta = torch.ones((steps, layers, 2, 4, 4), dtype=rows[0].dtype, device=rows[0].device)
    for rank, row in enumerate(rows):
        cfg, destination = divmod(rank, 4)
        for column, source in enumerate(s for s in range(4) if s != destination):
            beta[:, :, cfg, destination, source] = row[:, :, column]
    return beta


class PairKVProcessor:
    def __init__(self, original, trainer, layer_index):
        self.original = original
        self.trainer = trainer
        self.index = layer_index

    def __call__(self, attn, hidden_states, encoder_hidden_states=None,
                 attention_mask=None, temb=None, *args, **kwargs):
        tr = self.trainer
        if tr.mode != 'student':
            return self.original(attn, hidden_states, encoder_hidden_states=encoder_hidden_states,
                                 attention_mask=attention_mask, temb=temb, *args, **kwargs)
        if encoder_hidden_states is not None or attention_mask is not None:
            raise NotImplementedError('Pair KV reference supports unmasked self-attention only')
        if getattr(attn, 'spatial_norm', None) is not None:
            raise NotImplementedError('SpatialNorm is not supported by this reference')
        if kwargs.get('scale', 1.0) != 1.0:
            raise NotImplementedError('LoRA scale is not supported')
        residual = hidden_states
        ndim = hidden_states.ndim
        if ndim == 4:
            b, channels, h, w = hidden_states.shape
            hidden_states = hidden_states.view(b, channels, h * w).transpose(1, 2)
        if getattr(attn, 'group_norm', None) is not None:
            hidden_states = attn.group_norm(hidden_states.transpose(1, 2)).transpose(1, 2)
        local = token_slice(hidden_states, tr.spatial_rank, tr.spatial_size)
        query = attn.to_q(local)
        current = torch.stack([attn.to_k(local), attn.to_v(local)])
        if tr.force_fresh:
            old = torch.zeros_like(current)
        else:
            old = tr.previous.get(self.index)
            if old is None or old.shape != current.shape:
                raise RuntimeError('Previous detached teacher KV cache is missing or incompatible')
            old = old.to(current.device, dtype=current.dtype)
        packed = torch.stack([current, old])
        gathered = differentiable_gather(packed, tr.spatial_group)
        beta = current.new_tensor(1.0) if tr.force_fresh else tr.betas.row(tr.step_index)[self.index]
        key, value = merge_directed_kv(gathered, tr.spatial_rank, beta).unbind(0)
        batch, _, inner = query.shape
        heads = attn.heads
        dim = inner // heads
        query = query.view(batch, -1, heads, dim).transpose(1, 2)
        key = key.view(batch, -1, heads, dim).transpose(1, 2)
        value = value.view(batch, -1, heads, dim).transpose(1, 2)
        if getattr(attn, 'norm_q', None) is not None:
            query = attn.norm_q(query)
        if getattr(attn, 'norm_k', None) is not None:
            key = attn.norm_k(key)
        # Attention's default scale is head_dim**-0.5 in the audited SDXL model.
        if not math.isclose(float(attn.scale), dim ** -0.5, rel_tol=1e-6):
            raise NotImplementedError('Nonstandard attention scale')
        output = F.scaled_dot_product_attention(query, key, value, dropout_p=0.0, is_causal=False)
        output = output.transpose(1, 2).reshape(batch, -1, inner).to(query.dtype)
        output = attn.to_out[1](attn.to_out[0](output))
        shards = differentiable_gather(output, tr.spatial_group)
        output = torch.cat(list(shards.unbind(0)), dim=1)
        if ndim == 4:
            output = output.transpose(1, 2).reshape(b, channels, h, w)
        if attn.residual_connection:
            output = output + residual
        return output / attn.rescale_output_factor
