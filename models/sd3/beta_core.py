"""Differentiable branch-local spatial transport for SD3 beta training."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from diffusers.models.attention import Attention


class Gather(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value, group):
        ctx.group = group
        ctx.rank = dist.get_rank(group)
        out = [torch.empty_like(value) for _ in range(dist.get_world_size(group))]
        dist.all_gather(out, value.contiguous(), group=group)
        return torch.stack(out)

    @staticmethod
    def backward(ctx, gradient):
        original_dtype=gradient.dtype
        gradient = gradient.float().contiguous()
        dist.all_reduce(gradient, op=dist.ReduceOp.SUM, group=ctx.group)
        return gradient[ctx.rank].to(original_dtype).contiguous(), None


def gather(value, group):
    return Gather.apply(value, group)


class BetaTable(nn.Module):
    """Local directed [step, layer, remote/source rank] gates; CFG/destination live on this rank."""
    def __init__(self,steps,layers,spatial,destination,initial=.95,warmup=1,device="cuda"):
        super().__init__()
        if not (0<initial<1 and 1<=warmup<steps and 0<=destination<spatial):
            raise ValueError("invalid beta initialization")
        self.steps,self.layers,self.spatial,self.destination,self.warmup=steps,layers,spatial,destination,warmup
        self.logits=nn.Parameter(torch.full((steps,layers,spatial),math.log(initial/(1-initial)),device=device,dtype=torch.float32))
        self.register_buffer("remote",torch.arange(spatial,device=device)!=destination)
    def value(self,step,layer,source):
        if step<self.warmup or source==self.destination:return self.logits.new_tensor(1.)
        return self.logits[step,layer,source].sigmoid()
    def values(self):
        active=(torch.arange(self.steps,device=self.logits.device)>=self.warmup)[:,None,None] & self.remote[None,None,:]
        return torch.where(active,self.logits.sigmoid(),torch.ones_like(self.logits))


@dataclass
class Layout:
    active_world: int
    global_rank: int
    group: object

    def __post_init__(self):
        if self.active_world not in (4, 8):
            raise ValueError(self.active_world)
        self.spatial_size = self.active_world // 2
        self.branch = self.global_rank // self.spatial_size
        self.spatial_rank = self.global_rank % self.spatial_size
        if self.branch not in (0, 1):
            raise ValueError("rank is outside active CFG2 layout")


class StudentJointProcessor:
    def __init__(self, layer, trainer, original):
        self.layer, self.trainer, self.original = layer, trainer, original

    def __call__(self, attn: Attention, hidden_states, encoder_hidden_states=None,
                 attention_mask=None, *args, **kwargs):
        tr = self.trainer
        if tr.mode != "student":
            return self.original(attn, hidden_states, encoder_hidden_states=encoder_hidden_states,
                                 attention_mask=attention_mask, *args, **kwargs)
        if attention_mask is not None or encoder_hidden_states is None:
            raise ValueError("SD3 joint attention requires unmasked context")
        batch = hidden_states.shape[0]
        if batch != 1:
            raise ValueError("student keeps exactly one CFG branch")

        def finite(name, tensor):
            if not torch.isfinite(tensor).all():
                count = int((~torch.isfinite(tensor)).sum().detach().cpu())
                raise RuntimeError(
                    f"nonfinite {name} at step={tr.step_index} layer={self.layer} "
                    f"count={count} shape={tuple(tensor.shape)} dtype={tensor.dtype}"
                )

        finite("hidden_in", hidden_states)
        finite("context_in", encoder_hidden_states)

        query = attn.to_q(hidden_states)
        key, value = attn.to_k(hidden_states), attn.to_v(hidden_states)
        finite("raw_q", query)
        finite("raw_k", key)
        finite("raw_v", value)
        inner, heads = key.shape[-1], attn.heads
        head_dim = inner // heads
        query = query.view(batch, -1, heads, head_dim)
        if attn.norm_q is not None:
            query = attn.norm_q(query)

        current = torch.cat((key, value), dim=-1)
        old = tr.previous.get(self.layer)
        if old is None or old.shape != current.shape:
            raise RuntimeError(f"missing previous teacher KV for layer {self.layer}")
        old = old.to(current.device, current.dtype)
        finite("previous_teacher_kv", old)
        packed = gather(torch.stack((current, old)), tr.layout.group)
        finite("gathered_kv", packed)
        pieces = []
        for source in range(tr.layout.spatial_size):
            fresh, stale = packed[source].unbind(0)
            beta = current.new_tensor(1.0) if tr.control else tr.betas.value(tr.step_index,self.layer,source)
            pieces.append(fresh if source == tr.layout.spatial_rank else
                          (beta.float() * fresh.float() + (1 - beta.float()) * stale.float()).to(fresh.dtype))
        key, value = torch.cat(pieces, dim=1).chunk(2, dim=-1)
        key = key.view(batch, -1, heads, head_dim)
        value = value.view(batch, -1, heads, head_dim)
        if attn.norm_k is not None:
            key = attn.norm_k(key)

        cq = attn.add_q_proj(encoder_hidden_states).view(batch, -1, heads, head_dim)
        ck = attn.add_k_proj(encoder_hidden_states).view(batch, -1, heads, head_dim)
        cv = attn.add_v_proj(encoder_hidden_states).view(batch, -1, heads, head_dim)
        finite("context_q", cq)
        finite("context_k", ck)
        finite("context_v", cv)
        if attn.norm_added_q is not None:
            cq = attn.norm_added_q(cq)
        if attn.norm_added_k is not None:
            ck = attn.norm_added_k(ck)
        image_tokens = query.shape[1]
        query = torch.cat((query, cq), dim=1).transpose(1, 2)
        key = torch.cat((key, ck), dim=1).transpose(1, 2)
        value = torch.cat((value, cv), dim=1).transpose(1, 2)
        finite("normalized_q", query)
        finite("normalized_k", key)
        finite("attention_v", value)
        output = F.scaled_dot_product_attention(query, key, value, dropout_p=0.0,
                                                is_causal=False)
        finite("attention_output", output)
        output = output.transpose(1, 2).reshape(batch, -1, inner).to(query.dtype)
        image, context = output[:, :image_tokens], output[:, image_tokens:]
        if not attn.context_pre_only:
            context = attn.to_add_out(context)
        image = attn.to_out[1](attn.to_out[0](image))
        finite("image_output", image)
        if context is not None:
            finite("context_output", context)
        return image, context


def student_forward(transformer, trainer, hidden_states, encoder_hidden_states,
                    pooled_projections, timestep):
    """Run one CFG branch and one height stripe; return only the local prediction."""
    layout = trainer.layout
    batch, _, latent_h, latent_w = hidden_states.shape
    if batch != 1:
        raise ValueError(batch)
    patch = transformer.config.patch_size
    token_h, token_w = latent_h // patch, latent_w // patch
    if token_h % layout.spatial_size:
        raise ValueError("token height does not divide spatial group")
    local_h = token_h // layout.spatial_size
    hidden_states = transformer.pos_embed(hidden_states)
    hidden_states = hidden_states.view(1, token_h, token_w, -1)
    row0 = layout.spatial_rank * local_h
    hidden_states = hidden_states[:, row0:row0 + local_h].reshape(1, local_h * token_w, -1)
    temb = transformer.time_text_embed(timestep, pooled_projections)
    encoder_hidden_states = transformer.context_embedder(encoder_hidden_states)
    from torch.utils.checkpoint import checkpoint, set_checkpoint_early_stop
    for index,block in enumerate(transformer.transformer_blocks):
        def forward(image,context,embedding,_block=block):
            return _block(hidden_states=image,encoder_hidden_states=context,temb=embedding)
        if trainer.gradient_checkpointing and torch.is_grad_enabled():
            # Recompute identically on every rank, including collective order.
            with set_checkpoint_early_stop(False):
                encoder_hidden_states,hidden_states=checkpoint(forward,hidden_states,encoder_hidden_states,temb,use_reentrant=False)
        else:
            encoder_hidden_states,hidden_states=forward(hidden_states,encoder_hidden_states,temb)
        if encoder_hidden_states is not None and index < len(transformer.transformer_blocks)-1:
            context_fp32=gather(encoder_hidden_states.float(),layout.group).mean(0)
            encoder_hidden_states=context_fp32.to(encoder_hidden_states.dtype)
    hidden_states = transformer.proj_out(transformer.norm_out(hidden_states, temb))
    hidden_states = hidden_states.reshape(1, local_h, token_w, patch, patch,
                                          transformer.out_channels)
    hidden_states = torch.einsum("nhwpqc->nchpwq", hidden_states)
    return hidden_states.reshape(1, transformer.out_channels, local_h * patch,
                                 token_w * patch).contiguous()

