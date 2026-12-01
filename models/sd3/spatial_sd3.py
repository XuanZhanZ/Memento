"""SD3 CFG2 x spatial2/4; cache-owning packed transport.

Ranks 0/1 compute the unconditional branch and ranks 2/3 compute the
conditional branch.  Within each branch, the two ranks own horizontal halves
of the image token grid.  Layer collectives stay inside the two-rank spatial
groups; the two CFG predictions are exchanged only once at the end of each
fresh denoising step so the unmodified Diffusers scheduler can apply guidance.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, Optional, Set

import torch
import torch.distributed as dist
import torch.nn.functional as F
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from diffusers.models.attention import Attention


@dataclass
class LayerState:
    buffers: Optional[list[torch.Tensor]] = None
    handle: object = None


@dataclass
class PackedBatchState:
    layers: tuple[int, ...]
    buffers: list[torch.Tensor]
    send_tensor: torch.Tensor
    handle: object


@dataclass
class PackedSlabState:
    send: torch.Tensor
    buffers: list[torch.Tensor]


class SpatialCoordinator:
    def __init__(self, world_size: int, rank: int, steps: int, warmup_steps: int,
                 mode: str, reuse_fraction: float = 0.0, refresh_interval: int = 5,
                 whole_step_reuse: Optional[Set[int]] = None,
                 strict_diagnostics: bool = False,
                 context_sync_interval: int = 1):
        if world_size not in (4,8):
            raise ValueError("Requires CFG2 x spatial2/4")
        if mode not in {"distrifusion", "memento", "full_sync"}:
            raise ValueError(mode)
        self.world_size = world_size
        self.rank = rank
        self.spatial_size = world_size // 2
        self.cfg_branch = rank // self.spatial_size
        self.spatial_rank = rank % self.spatial_size
        # Every process must create all groups in the same order.
        spatial_groups = [dist.new_group(ranks=list(range(branch*self.spatial_size,(branch+1)*self.spatial_size))) for branch in range(2)]
        cfg_groups = [dist.new_group(ranks=[i,i+self.spatial_size]) for i in range(self.spatial_size)]
        self.spatial_group = spatial_groups[self.cfg_branch]
        self.cfg_group = cfg_groups[self.spatial_rank]
        self.steps = steps
        self.warmup_steps = warmup_steps
        self.mode = mode
        self.reuse_fraction = reuse_fraction
        self.refresh_interval = refresh_interval
        self.step = 0
        self.whole_step_reuse = set(whole_step_reuse or ())
        self.strict_diagnostics = strict_diagnostics
        if context_sync_interval < 1:
            raise ValueError("context_sync_interval must be >= 1")
        self.context_sync_interval = context_sync_interval
        if 0 in self.whole_step_reuse:
            raise ValueError("Denoising step 0 must be computed")
        if any(x < 0 or x >= steps for x in self.whole_step_reuse):
            raise ValueError(f"Invalid whole-step plan: {sorted(self.whole_step_reuse)}")
        self.cached_output: Optional[torch.Tensor] = None
        self.reused_whole_steps = 0
        self.layers: Dict[int, LayerState] = {}
        # Normal Memento steps consume the previous remote K/V while the
        # current local K/V is prepared for a later step.  This makes it safe
        # to delay the update until four consecutive blocks have produced
        # their K/V, then issue one packed collective instead of four small
        # collectives.  Warmup/full-sync steps remain exact per-layer gathers.
        self.layer_pack_size = int(os.environ.get("SD3_LAYER_PACK_SIZE", "4"))
        self.packed_batches: Dict[int, PackedBatchState] = {}
        self.packed_slabs: Dict[int, PackedSlabState] = {}
        self.pending_locals: Dict[int, list[tuple[int, torch.Tensor]]] = {}
        self.packed_calls = 0
        self.calls = 0
        self.bytes_per_rank = 0
        self.cfg_merge_calls = 0
        self.cfg_merge_bytes_per_rank = 0
        self.context_sync_calls = 0
        self.context_sync_bytes_per_rank = 0
        self.skipped = 0

    def _state(self, layer: int, kv: torch.Tensor) -> LayerState:
        state = self.layers.setdefault(layer, LayerState())
        if state.buffers is None:
            state.buffers = [torch.empty_like(kv) for _ in range(self.spatial_size)]
        return state

    def _wait(self, state: LayerState) -> None:
        if state.handle is not None:
            state.handle.wait()
            state.handle = None

    def _complete_packed_batch(self, group_index: int) -> None:
        batch = self.packed_batches.pop(group_index, None)
        if batch is None:
            return
        batch.handle.wait()
        for packed_index, layer in enumerate(batch.layers):
            state = self.layers[layer]
            # Cache slots own storage; receive slabs are reusable transport.
            for cached, received in zip(state.buffers, batch.buffers):
                cached.copy_(received[packed_index])

    def _launch_packed_batch(self, group_index: int) -> None:
        pending = self.pending_locals.pop(group_index, [])
        if not pending:
            return
        layers = tuple(layer for layer, _ in pending)
        template = pending[0][1]
        slab = self.packed_slabs.get(group_index)
        if slab is None:
            shape = (self.layer_pack_size, *template.shape)
            slab = PackedSlabState(
                send=torch.empty(shape, dtype=template.dtype, device=template.device),
                buffers=[
                    torch.empty(shape, dtype=template.dtype, device=template.device)
                    for _ in range(self.spatial_size)
                ],
            )
            self.packed_slabs[group_index] = slab
        active = len(pending)
        for packed_index, (_, kv) in enumerate(pending):
            slab.send[packed_index].copy_(kv)
        send_tensor = slab.send[:active]
        buffers = [rank_buffer[:active] for rank_buffer in slab.buffers]
        handle = dist.all_gather(
            buffers, send_tensor, group=self.spatial_group, async_op=True
        )
        self.packed_batches[group_index] = PackedBatchState(
            layers=layers,
            buffers=buffers,
            send_tensor=send_tensor,
            handle=handle,
        )
        self.calls += 1
        self.packed_calls += 1
        self.bytes_per_rank += send_tensor.numel() * send_tensor.element_size()

    def _should_send(self, layer: int) -> bool:
        if self.mode != "memento":
            return True
        if self.step <= self.warmup_steps or self.step % self.refresh_interval == 0:
            return True
        # Deterministic fallback mask; learned policies override this predicate.
        period = 1000
        score = ((layer * 2654435761) % period) / period
        return score >= self.reuse_fraction

    def exchange(self, layer: int, kv: torch.Tensor) -> torch.Tensor:
        kv = kv.contiguous()
        state = self._state(layer, kv)
        synchronous = (self.mode == "full_sync" or self.step <= self.warmup_steps or self.step % 4 == 0 or self.step >= self.steps - 2)

        if synchronous:
            if layer % self.layer_pack_size == 0:
                self._complete_packed_batch(layer // self.layer_pack_size)
            self._wait(state)
            dist.all_gather(
                state.buffers, kv, group=self.spatial_group, async_op=False
            )
            self.calls += 1
            self.bytes_per_rank += kv.numel() * kv.element_size()
        else:
            group_index = layer // self.layer_pack_size
            group_offset = layer % self.layer_pack_size
            if group_offset == 0:
                self._complete_packed_batch(group_index)

        pieces = list(state.buffers)
        pieces[self.spatial_rank] = kv
        full_kv = torch.cat(pieces, dim=1)

        if not synchronous:
            if self.step < self.steps - 1:
                if self._should_send(layer):
                    self.pending_locals.setdefault(group_index, []).append(
                        (layer, kv)
                    )
                else:
                    self.skipped += 1

                last_layer_in_pack = group_offset == self.layer_pack_size - 1
                if last_layer_in_pack:
                    self._launch_packed_batch(group_index)
        return full_kv

    def merge_cfg(self, branch_output: torch.Tensor) -> torch.Tensor:
        """Return [unconditional, conditional] predictions on every rank."""
        if branch_output.shape[0] != 1:
            raise ValueError(f"Expected one local CFG branch, got {branch_output.shape}")
        branches = [torch.empty_like(branch_output) for _ in range(2)]
        dist.all_gather(branches, branch_output.contiguous(), group=self.cfg_group)
        self.cfg_merge_calls += 1
        self.cfg_merge_bytes_per_rank += (
            branch_output.numel() * branch_output.element_size()
        )
        # cfg_group ranks are [unconditional rank, conditional rank].
        return torch.cat(branches, dim=0)

    def finish(self) -> None:
        for group_index in list(self.packed_batches):
            self._complete_packed_batch(group_index)
        for state in self.layers.values():
            self._wait(state)

    def reset_sample(self) -> None:
        self.step = 0
        self.cached_output = None


class SpatialJointAttnProcessor:
    """SD3 joint attention with spatial image K/V exchange."""

    def __init__(self, layer: int, coordinator: SpatialCoordinator):
        self.layer = layer
        self.coordinator = coordinator

    def __call__(self, attn: Attention, hidden_states: torch.FloatTensor,
                 encoder_hidden_states: torch.FloatTensor = None,
                 attention_mask: Optional[torch.FloatTensor] = None, *args, **kwargs):
        if attention_mask is not None or encoder_hidden_states is None:
            raise ValueError("SD3 requires unmasked joint attention")
        batch_size = hidden_states.shape[0]
        if batch_size != 1:
            raise ValueError(f"CFG branch must be batch 1, got {batch_size}")

        query = attn.to_q(hidden_states)
        key = attn.to_k(hidden_states)
        value = attn.to_v(hidden_states)
        inner_dim = key.shape[-1]
        head_dim = inner_dim // attn.heads

        query = query.view(batch_size, -1, attn.heads, head_dim)
        key = key.view(batch_size, -1, attn.heads, head_dim)
        value = value.view(batch_size, -1, attn.heads, head_dim)
        if attn.norm_q is not None:
            query = attn.norm_q(query)
        if attn.norm_k is not None:
            key = attn.norm_k(key)

        full_kv = self.coordinator.exchange(
            self.layer, torch.cat((key, value), dim=-1)
        )
        key, value = full_kv.chunk(2, dim=-1)

        context_query = attn.add_q_proj(encoder_hidden_states).view(
            batch_size, -1, attn.heads, head_dim
        )
        context_key = attn.add_k_proj(encoder_hidden_states).view(
            batch_size, -1, attn.heads, head_dim
        )
        context_value = attn.add_v_proj(encoder_hidden_states).view(
            batch_size, -1, attn.heads, head_dim
        )
        if attn.norm_added_q is not None:
            context_query = attn.norm_added_q(context_query)
        if attn.norm_added_k is not None:
            context_key = attn.norm_added_k(context_key)

        image_tokens = query.shape[1]
        query = torch.cat((query, context_query), dim=1).transpose(1, 2)
        key = torch.cat((key, context_key), dim=1).transpose(1, 2)
        value = torch.cat((value, context_value), dim=1).transpose(1, 2)
        output = F.scaled_dot_product_attention(
            query, key, value, dropout_p=0.0, is_causal=False
        ).transpose(1, 2).reshape(batch_size, -1, inner_dim).to(query.dtype)

        image_output = output[:, :image_tokens]
        context_output = output[:, image_tokens:]
        if not attn.context_pre_only:
            context_output = attn.to_add_out(context_output)
        image_output = attn.to_out[1](attn.to_out[0](image_output))
        return image_output, context_output


def install_spatial_transformer(transformer, coordinator: SpatialCoordinator):
    """Install processors and a spatial forward method on an SD3 transformer."""
    import types
    from diffusers.models.modeling_outputs import Transformer2DModelOutput

    for index, block in enumerate(transformer.transformer_blocks):
        block.attn.processor = SpatialJointAttnProcessor(index, coordinator)

    def spatial_forward(self, hidden_states, encoder_hidden_states=None,
                        pooled_projections=None, timestep=None,
                        joint_attention_kwargs=None, return_dict=True,
                        controlnet_block_samples=None,
                        controlnet_blocks_repeat=False, **kwargs):
        if joint_attention_kwargs:
            unsupported = set(joint_attention_kwargs) - {"scale"}
            if unsupported:
                raise ValueError(f"Unsupported joint attention kwargs: {unsupported}")
        if controlnet_block_samples is not None:
            raise ValueError("ControlNet is outside this benchmark")

        # A beta-derived whole-step plan reuses the previous full noise
        # prediction.  This bypasses all 24 transformer blocks and every
        # associated collective for that denoising step.  The cached tensor is
        # already identical on all ranks because fresh steps end in all_gather.
        if coordinator.step in coordinator.whole_step_reuse:
            if coordinator.cached_output is None:
                raise RuntimeError("Whole-step reuse requested before a fresh prediction")
            output = coordinator.cached_output
            coordinator.step += 1
            coordinator.reused_whole_steps += 1
            if return_dict:
                return Transformer2DModelOutput(sample=output)
            return (output,)

        if hidden_states.shape[0] != 2:
            raise ValueError(
                f"Diffusers CFG input must contain [uncond, cond], got {hidden_states.shape}"
            )

        # Keep exactly one CFG branch on each two-rank spatial group.  Native
        # Diffusers orders the negative/unconditional branch first.
        branch = slice(coordinator.cfg_branch, coordinator.cfg_branch + 1)
        hidden_states = hidden_states[branch]
        encoder_hidden_states = encoder_hidden_states[branch]
        pooled_projections = pooled_projections[branch]
        if timestep.ndim and timestep.shape[0] == 2:
            timestep = timestep[branch]

        batch, _, latent_h, latent_w = hidden_states.shape
        patch = self.config.patch_size
        token_h, token_w = latent_h // patch, latent_w // patch
        if token_h % coordinator.spatial_size:
            raise ValueError("Token height must be divisible by spatial group size")
        local_token_h = token_h // coordinator.spatial_size

        # Patch projection is cheap and stays full-size so every rank uses the
        # exact native positional embedding before selecting its row shard.
        hidden_states = self.pos_embed(hidden_states)
        hidden_states = hidden_states.view(batch, token_h, token_w, -1)
        row0 = coordinator.spatial_rank * local_token_h
        hidden_states = hidden_states[:, row0:row0 + local_token_h].reshape(
            batch, local_token_h * token_w, -1
        )
        temb = self.time_text_embed(timestep, pooled_projections)
        encoder_hidden_states = self.context_embedder(encoder_hidden_states)

        for block_index, block in enumerate(self.transformer_blocks):
            encoder_hidden_states, hidden_states = block(
                hidden_states=hidden_states,
                encoder_hidden_states=encoder_hidden_states,
                temb=temb,
            )
            # Context tokens are sequentially dependent across transformer
            # blocks, but synchronizing them after the final block is provably
            # dead work because the final context output is not consumed.
            # For intervals > 1, ranks retain their local context update for a
            # small block window and reconcile at the next boundary.  This is
            # a communication-reuse knob and must be quality-audited.
            context_is_consumed = block_index < len(self.transformer_blocks) - 1
            should_sync_context = (
                context_is_consumed
                and (block_index + 1) % coordinator.context_sync_interval == 0
            )
            if (
                encoder_hidden_states is not None
                and coordinator.mode != "full_sync"
                and should_sync_context
                and getattr(coordinator, "_context_needs_sync", True)
            ):
                # Scale before the FP16 reduction. Summing four otherwise-finite
                # context tensors first can overflow FP16 even though their mean
                # is representable, poisoning all later blocks with Inf/NaN.
                encoder_hidden_states.mul_(1.0 / coordinator.spatial_size)
                dist.all_reduce(
                    encoder_hidden_states,
                    op=dist.ReduceOp.SUM,
                    group=coordinator.spatial_group,
                )
                coordinator.context_sync_calls += 1
                coordinator.context_sync_bytes_per_rank += (
                    encoder_hidden_states.numel()
                    * encoder_hidden_states.element_size()
                )

            # Diagnostic-only fail-closed check.  It costs one extra global
            # synchronization per block, so production timing disables it.
            # The audited strict path remains available for debugging.
            if coordinator.strict_diagnostics:
                nonfinite = torch.tensor(
                    [
                        int(not torch.isfinite(hidden_states).all()),
                        int(
                            encoder_hidden_states is not None
                            and not torch.isfinite(encoder_hidden_states).all()
                        ),
                    ],
                    device=hidden_states.device,
                    dtype=torch.int32,
                )
                dist.all_reduce(nonfinite, op=dist.ReduceOp.MAX)
                if int(nonfinite.max().item()):
                    raise RuntimeError(
                        f"NONFINITE_AFTER_BLOCK_{block_index}: "
                        f"image={int(nonfinite[0].item())}, "
                        f"context={int(nonfinite[1].item())}"
                    )

        hidden_states = self.proj_out(self.norm_out(hidden_states, temb))
        hidden_states = hidden_states.reshape(
            batch, local_token_h, token_w, patch, patch, self.out_channels
        )
        hidden_states = torch.einsum("nhwpqc->nchpwq", hidden_states)
        local_output = hidden_states.reshape(
            batch, self.out_channels, local_token_h * patch, token_w * patch
        ).contiguous()
        gathered = [torch.empty_like(local_output) for _ in range(coordinator.spatial_size)]
        dist.all_gather(
            gathered, local_output, group=coordinator.spatial_group, async_op=False
        )
        branch_output = torch.cat(gathered, dim=2)
        output = coordinator.merge_cfg(branch_output)
        coordinator.cached_output = output.detach()
        coordinator.step += 1
        if return_dict:
            return Transformer2DModelOutput(sample=output)
        return (output,)

    transformer.forward = types.MethodType(spatial_forward, transformer)
    return transformer
