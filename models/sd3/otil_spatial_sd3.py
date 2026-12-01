"""Independent OTIL-style dynamic polling for SD3 CFG2 x spatial2/4.

Rank-local image-token blocks are scored using layer-0 K/V change. The selected
indices are exchanged once per partial-refresh step and used by all layers.
The local K/V always stays current; context is reconciled after partial updates.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.distributed as dist

from memento_runtime import otil_full_refresh
from spatial_sd3 import SpatialCoordinator as BaseCoordinator


class SpatialCoordinator(BaseCoordinator):
    """Drop-in coordinator whose post-warmup exchange follows OTIL."""

    def __init__(self, world_size: int, rank: int, steps: int, *,
                 fraction: float = .85, prefix: int = 5, refresh: int = 0,
                 tile_size: int = 4):
        if world_size not in (4,8) or not (0<fraction<=1 and 1<=prefix<=steps and refresh>=0):
            raise ValueError("Invalid OTIL configuration")
        if tile_size<1 or (64//(world_size//2))%tile_size:
            raise ValueError("Tile size must divide the local SD3 image-token grid")
        super().__init__(
            world_size, rank, steps, prefix-1, "distrifusion",
            reuse_fraction=0.0, refresh_interval=steps+1,
            whole_step_reuse=set(), context_sync_interval=1,
        )
        self.mode = "otil"
        self.otil_block_tokens = tile_size
        self.otil_fraction = fraction
        self.otil_prefix = prefix
        self.otil_refresh = refresh
        self._context_needs_sync = False
        self.otil_index_calls = 0
        self.otil_index_bytes = 0
        self.otil_kv_bytes = 0
        self.otil_selected_blocks = 0
        self.otil_total_blocks = 0
        self._otil_prev: Optional[torch.Tensor] = None
        self._otil_available: Optional[torch.Tensor] = None
        self._otil_local_indices: Optional[torch.Tensor] = None
        self._otil_all_indices: Optional[list[torch.Tensor]] = None
        self._otil_index_step = -1

    def reset_sample(self) -> None:
        super().reset_sample()
        self._context_needs_sync = False
        self.otil_selected_blocks = 0
        self.otil_total_blocks = 0
        self.otil_index_calls = 0
        self.otil_index_bytes = 0
        self.otil_kv_bytes = 0
        self._otil_prev = None
        self._otil_available = None
        self._otil_local_indices = None
        self._otil_all_indices = None
        self._otil_index_step = -1

    def _block_token_indices(self, block_ids: torch.Tensor, token_h: int,
                             token_w: int) -> torch.Tensor:
        block = self.otil_block_tokens
        blocks_w = token_w // block
        rows = block_ids // blocks_w
        cols = block_ids % blocks_w
        offsets = torch.arange(block, device=block_ids.device)
        yy = rows[:, None, None] * block + offsets[None, :, None]
        xx = cols[:, None, None] * block + offsets[None, None, :]
        return (yy * token_w + xx).reshape(-1)

    def _prepare_step_indices(self, kv: torch.Tensor) -> None:
        # SD3 1024x1024 has a 64x64 image-token grid, split along height.
        tokens = kv.shape[1]
        token_w = 64
        if tokens % token_w:
            raise ValueError(f"Unexpected local token count: {tokens}")
        token_h = tokens // token_w
        block = self.otil_block_tokens
        if token_h % block or token_w % block:
            raise ValueError((token_h, token_w, block))
        blocks_h, blocks_w = token_h // block, token_w // block
        total = blocks_h * blocks_w
        choose = max(1, int(total * self.otil_fraction))
        current = kv.detach().float().reshape(
            1, token_h, token_w, kv.shape[2], kv.shape[3]
        )
        current_blocks = current.reshape(
            1, blocks_h, block, blocks_w, block, kv.shape[2], kv.shape[3]
        ).permute(0, 1, 3, 2, 4, 5, 6).reshape(total, -1)
        if self._otil_prev is None:
            scores = torch.zeros(total, device=kv.device)
        else:
            previous = self._otil_prev.reshape(
                1, token_h, token_w, kv.shape[2], kv.shape[3]
            ).reshape(
                1, blocks_h, block, blocks_w, block, kv.shape[2], kv.shape[3]
            ).permute(0, 1, 3, 2, 4, 5, 6).reshape(total, -1)
            scores = 1.0 - torch.nn.functional.cosine_similarity(
                current_blocks, previous, dim=1, eps=1e-8
            )
        self._otil_prev = kv.detach().clone()
        if self._otil_available is None or int(self._otil_available.sum()) < choose:
            self._otil_available = torch.ones(total, dtype=torch.bool, device=kv.device)
        masked = scores.masked_fill(~self._otil_available, float("-inf"))
        block_ids = torch.topk(masked, k=choose, largest=True, sorted=True).indices
        self._otil_available[block_ids] = False
        token_indices = self._block_token_indices(block_ids, token_h, token_w)
        all_indices = [torch.empty_like(token_indices) for _ in range(self.spatial_size)]
        dist.all_gather(all_indices, token_indices, group=self.spatial_group)
        self._otil_local_indices = token_indices
        self._otil_all_indices = all_indices
        self._otil_index_step = self.step
        self.calls += 1
        index_bytes = token_indices.numel() * token_indices.element_size()
        self.bytes_per_rank += index_bytes
        self.otil_index_calls += 1
        self.otil_index_bytes += index_bytes
        self.otil_selected_blocks += choose
        self.otil_total_blocks += total

    def exchange(self, layer: int, kv: torch.Tensor) -> torch.Tensor:
        kv = kv.contiguous()
        state = self._state(layer, kv)
        fresh = otil_full_refresh(self.step,self.steps,self.otil_prefix,self.otil_refresh)
        self._context_needs_sync = not fresh
        if fresh:
            self._wait(state)
            dist.all_gather(state.buffers, kv, group=self.spatial_group)
            self.calls += 1
            value_bytes = kv.numel() * kv.element_size()
            self.bytes_per_rank += value_bytes
            self.otil_kv_bytes += value_bytes
            if layer == 0:
                self._otil_prev = kv.detach().clone()
                self._otil_available = None
            pieces = list(state.buffers)
            pieces[self.spatial_rank] = kv
            return torch.cat(pieces, dim=1)

        if layer == 0:
            self._prepare_step_indices(kv)
        if self._otil_index_step != self.step:
            raise RuntimeError("OTIL indices were not prepared for this step")
        local_indices = self._otil_local_indices
        all_indices = self._otil_all_indices
        payload = kv.index_select(1, local_indices).contiguous()
        gathered = [torch.empty_like(payload) for _ in range(self.spatial_size)]
        dist.all_gather(gathered, payload, group=self.spatial_group)
        self.calls += 1
        value_bytes = payload.numel() * payload.element_size()
        self.bytes_per_rank += value_bytes
        self.otil_kv_bytes += value_bytes
        for peer in range(self.spatial_size):
            state.buffers[peer].index_copy_(1, all_indices[peer], gathered[peer])
        pieces = list(state.buffers)
        pieces[self.spatial_rank] = kv
        return torch.cat(pieces, dim=1)

