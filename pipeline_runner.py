#!/usr/bin/env python3
"""Native PipeFusion beta training and matched hard communication reuse.

xDiT's receive buffers are not an autograd graph across ranks. Train with a
two-sided simultaneous-perturbation gradient of the actual guided prediction
MSE, not a cached-activation distance or a spatial beta projection.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import time
from pathlib import Path

import torch
import torch.distributed as dist

from memento_runtime import choose_rows, probe_gpu, save_json
from pipeline_beta import AXES, OBJECTIVE, eligible_steps, validate_export, validate_pipeline_policy
from pipeline_boundary import PipelineBoundary, PredictionTape


def load_pipeline(a, rows):
    from xfuser import xFuserArgs
    dtype = getattr(torch, a.dtype)
    pp = a.world // 2
    args = xFuserArgs(model=str(a.model_dir), height=1024, width=1024,
                      prompt=rows[0]["prompt"], negative_prompt="",
                      num_inference_steps=a.steps, seed=rows[0]["seed"],
                      warmup_steps=1, output_type="latent",
                      guidance_scale=4.5 if a.model == "sana" else 5.,
                      use_cfg_parallel=True, ulysses_degree=1, ring_degree=1,
                      pipefusion_parallel_degree=pp, num_pipeline_patch=pp,
                      no_use_resolution_binning=True)
    ec, ic = args.create_config()
    ec.runtime_config.dtype = dtype
    kw = dict(engine_config=ec, torch_dtype=dtype, local_files_only=True)
    if a.model == "sd3":
        from xfuser import xFuserStableDiffusion3Pipeline as Pipeline
        from transformers import T5TokenizerFast, T5EncoderModel
        kw.update(use_safetensors=True, variant="fp16",
                  tokenizer_3=T5TokenizerFast(tokenizer_file=str(a.model_dir / "tokenizer_3/tokenizer.json")),
                  text_encoder_3=T5EncoderModel.from_pretrained(
                      str(a.model_dir / "text_encoder_3"), torch_dtype=dtype,
                      variant="fp16", local_files_only=True))
    elif a.model == "sana":
        from xfuser import xFuserSanaPipeline as Pipeline
        from yunchang.kernels import AttnType
        if not hasattr(AttnType, "TORCH"):
            setattr(AttnType, "TORCH", AttnType.TORCH_FLASH)
    else:
        from xfuser import xFuserPixArtAlphaPipeline as Pipeline
    pipe = Pipeline.from_pretrained(str(a.model_dir), **kw).to("cuda")
    if a.model == "sana":
        pipe.vae.to(dtype)
        pipe.text_encoder.to(dtype)
    for name in ("transformer", "vae", "text_encoder", "text_encoder_2", "text_encoder_3"):
        module = getattr(pipe.module, name, None)
        if isinstance(module, torch.nn.Module):
            module.eval().requires_grad_(False)
            if any(p.requires_grad for p in module.parameters()):
                raise RuntimeError("Base parameters were not frozen")
    pipe.module.set_progress_bar_config(disable=True)
    pipe.prepare_run(ic, steps=3, sync_steps=1)
    return pipe


def run_pipeline(pipe, a, row, output_type):
    pipe.reset_activation_cache()
    return pipe(prompt=row["prompt"], negative_prompt="", height=1024, width=1024,
                guidance_scale=4.5 if a.model == "sana" else 5.,
                num_inference_steps=a.steps, output_type=output_type,
                generator=torch.Generator(device="cuda").manual_seed(row["seed"]),
                **({} if a.model == "sd3" else {"use_resolution_binning": False}))


def make_gates(logits, mask):
    return torch.where(mask, logits.sigmoid(), torch.ones_like(logits))


def perturb(logits, mask, radius, generator):
    """CPU deterministic Rademacher direction; protected gates remain fresh."""
    direction = (torch.randint(0, 2, logits.shape, generator=generator) * 2 - 1).to(logits.dtype)
    direction = direction * mask
    return make_gates(logits + radius * direction, mask), make_gates(logits - radius * direction, mask), direction


def estimated_gradient(loss_plus, loss_minus, radius, direction, logits, mask, regularizer):
    # Data term in logit space, then exact derivative of mean(beta^2).
    slope = (loss_plus - loss_minus) / (2 * radius)
    data = slope * direction
    beta = logits.sigmoid()
    penalty = (2 * regularizer / int(mask.sum())) * beta.square() * (1 - beta) * mask
    return data + penalty, slope


def reduce_loss(value):
    # The guided prediction is available on the final PP stage(s). Equal
    # reduction of their actual prediction MSE, not stage activation distance.
    pair = torch.tensor([0. if value is None else float(value.item()),
                         0. if value is None else 1.], dtype=torch.float64, device="cuda")
    dist.all_reduce(pair)
    if int(pair[1].item()) != 2:
        raise RuntimeError("Expected one final-stage prediction per CFG branch")
    result = float((pair[0] / pair[1]).item())
    if not math.isfinite(result):
        raise RuntimeError("Nonfinite prediction MSE")
    return result


def train(a, pipe, rows, folder, rank, cfg, stage, group, state):
    pp = a.world // 2
    mask = torch.zeros((a.steps, pp - 1, pp, 2), dtype=torch.bool)
    mask[eligible_steps(a.steps, a.prefix, a.refresh, a.tail)] = True
    logits = torch.full(mask.shape, math.log(a.initial_beta / (1 - a.initial_beta)), dtype=torch.float32)
    # SPSA supplies a first-order gradient estimate to Adam; model weights stay frozen.
    optimizer = torch.optim.Adam([logits.requires_grad_()], lr=a.lr)
    rng = torch.Generator(device="cpu").manual_seed(a.optimizer_seed)
    history = []
    verified = False
    control_mse = None

    def trajectory(row, mode, boundary_tape, teacher_pred=None, gates=None):
        probe_gpu(allow_own=True)
        dist.barrier()
        transport = PipelineBoundary(group, cfg=cfg, stage=stage, pp=pp,
                                     steps=a.steps, mode=mode, tape=boundary_tape, gates=gates)
        predictions = PredictionTape(pipe.scheduler, state, steps=a.steps, pp=pp, teacher=teacher_pred)
        # The no_grad graph break is deliberate; the estimated gradient comes
        # from complete teacher-forced predictions under two distinct gates.
        with torch.no_grad(), transport.installed(), predictions.installed():
            result = run_pipeline(pipe, a, row, "latent")
        predictions.verify(stage == pp - 1)
        if pipe.is_dp_last_group() and not torch.isfinite(result.images).all():
            raise RuntimeError("Nonfinite final latent")
        torch.cuda.synchronize()
        probe_gpu(allow_own=True)
        return predictions, transport.audit

    for index, row in enumerate(rows):
        started = time.perf_counter()
        tape = {}
        teacher, _ = trajectory(row, "teacher", tape)
        if stage < pp - 1 and len(tape) != (a.steps - 1) * pp:
            raise RuntimeError("Incomplete teacher activation tape")
        if index == 0 or a.control:
            replay, audit = trajectory(row, "student", tape, teacher.predictions, torch.ones_like(logits))
            if audit.get("mixed_send", 0):
                raise RuntimeError("Fresh control unexpectedly mixed activations")
            control_mse = reduce_loss(replay.loss())
            if control_mse > a.control_tolerance:
                raise RuntimeError(f"All-fresh replay MSE {control_mse:g} exceeds tolerance")
        record = dict(sample_id=row["sample_id"], seed=row["seed"], control_mse=control_mse if index == 0 or a.control else None)
        if not a.control:
            with torch.no_grad():
                plus, minus, direction = perturb(logits, mask, a.radius, rng)
            ppred, paudit = trajectory(row, "student", tape, teacher.predictions, plus)
            pmse = reduce_loss(ppred.loss())
            del ppred
            mpred, maudit = trajectory(row, "student", tape, teacher.predictions, minus)
            mmse = reduce_loss(mpred.loss())
            del mpred
            expected = len(eligible_steps(a.steps, a.prefix, a.refresh, a.tail)) * pp if stage < pp - 1 else 0
            if any(d.get("mixed_send", 0) != expected for d in (paudit, maudit)):
                raise RuntimeError("Student did not apply all trained boundary gates")
            with torch.no_grad():
                grad, slope = estimated_gradient(pmse, mmse, a.radius, direction, logits, mask, a.lambda_beta)
                if not torch.isfinite(grad).all():
                    raise RuntimeError("Nonfinite beta gradient estimate")
                verified |= abs(slope) > 0
                optimizer.zero_grad(set_to_none=True)
                logits.grad = grad
                optimizer.step()
                logits.clamp_(-8, 8)
                beta = make_gates(logits, mask)
            record.update(mse_plus=pmse, mse_minus=mmse, data_gradient_slope=slope,
                          fresh_beta_mean=float(beta[mask].mean()))
        record.update(seconds=time.perf_counter() - started, completed_samples=index + 1)
        history.append(record)
        save_json(folder / "history.json", history)
        print("TRAIN_SAMPLE", json.dumps(record), flush=True)
        del tape, teacher
        if index == 0 or a.control:
            del replay

    if not a.control and not verified:
        raise RuntimeError("No nonzero data-loss gradient observed; refusing to export beta")
    # All ranks independently apply identical CPU updates on a common reduced loss.
    # The aggregate verifies the actual coefficients agree before rank0 publishes.
    values = make_gates(logits.detach(), mask)
    if not a.control:
        peers = [None] * a.world
        dist.all_gather_object(peers, values.tolist())
        if any(x != peers[0] for x in peers):
            raise RuntimeError("Rank beta tables diverged")
    summary = dict(status="PASS", model=a.model, world=a.world, completed_samples=len(history),
                   updates=0 if a.control else len(history), base_weights_frozen=True,
                   nonzero_data_gradient_verified=verified, control_only=a.control,
                   mean_sample_seconds=statistics.mean(x["seconds"] for x in history))
    save_json(folder / "summary.json", summary)
    dist.barrier()
    if rank == 0 and not a.control:
        export = dict(version=1, kind="pipeline_beta", model=a.model,
                      objective=OBJECTIVE, optimizer="two-sided SPSA gradient estimate + Adam",
                      axes=AXES, shape=list(values.shape), world=a.world, steps=a.steps,
                      resolution=[1024, 1024], patches=pp, warmup=1, dtype=a.dtype,
                      prefix=a.prefix, refresh=a.refresh, tail=a.tail,
                      training_complete=True, training_mode="train",
                      completed_samples=len(history), requested_samples=a.samples,
                      updates=len(history), base_weights_frozen=True, not_proxy=True,
                      nonzero_data_gradient_verified=verified,
                      initial_beta=a.initial_beta, learning_rate=a.lr,
                      perturbation_radius=a.radius, lambda_beta=a.lambda_beta,
                      control_mse=control_mse, beta=values.tolist())
        validate_export(export, a.model)
        save_json(a.output / "pipeline_beta.json", export)
    dist.barrier()


def infer(a, pipe, rows, folder, rank, cfg, stage, group):
    pp = a.world // 2
    policy = json.loads(a.policy.read_text())
    reuse = validate_pipeline_policy(policy, a.model, a.world, a.steps)
    if policy["dtype"] != a.dtype:
        raise ValueError("Pipeline policy dtype mismatch")
    records = []
    output = pipe.is_dp_last_group()
    for index, row in enumerate([rows[0], *rows]):
        probe_gpu(allow_own=True)
        dist.barrier()
        transport = PipelineBoundary(group, cfg=cfg, stage=stage, pp=pp, steps=a.steps,
                                     mode="infer", reuse=reuse)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        with torch.no_grad(), transport.installed():
            result = run_pipeline(pipe, a, row, "pil")
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        probe_gpu(allow_own=True)
        local = dict(rank=rank, output=bool(output), seconds=elapsed, audit=dict(transport.audit),
                     peak_allocated_bytes=torch.cuda.max_memory_allocated())
        peers = [None] * a.world
        dist.all_gather_object(peers, local)
        for action in ("virtual_send", "virtual_recv"):
            if sum(p["audit"].get(action, 0) for p in peers) != len(reuse):
                raise RuntimeError("Pipeline skip count failed: " + action)
        if sum(p["output"] for p in peers) != 1:
            raise RuntimeError("Expected one output rank")
        if not index:
            continue
        if output:
            image = result.images[0]
            if image.size != (1024, 1024):
                raise RuntimeError("Unexpected image size")
            image.save(folder / (row["sample_id"] + ".png"))
        records.append(dict(sample_id=row["sample_id"], seed=row["seed"],
                            total_s=max(p["seconds"] for p in peers), ranks=peers))
        save_json(folder / "rows.json", records)
        print("DONE", row["sample_id"], records[-1]["total_s"], flush=True)
    save_json(folder / "summary.json", dict(status="PASS", method="pipe_memento",
              source_kind="pipeline_beta", model=a.model, world=a.world, steps=a.steps,
              samples=len(records), mean_seconds=statistics.mean(r["total_s"] for r in records),
              median_seconds=statistics.median(r["total_s"] for r in records), policy=policy))
    dist.barrier()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["train", "infer"])
    parser.add_argument("--model", choices=["sd3", "sana", "pixart"], required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--world", type=int, choices=[4, 8], required=True)
    parser.add_argument("--steps", type=int, choices=[20, 28], default=20)
    parser.add_argument("--dtype", choices=["float16", "bfloat16"], required=True)
    parser.add_argument("--samples", type=int, default=200)
    parser.add_argument("--policy", type=Path)
    parser.add_argument("--control", action="store_true")
    parser.add_argument("--prefix", type=int, default=3)
    parser.add_argument("--refresh", type=int, default=4)
    parser.add_argument("--tail", type=int, default=1)
    parser.add_argument("--lambda-beta", type=float, default=1e-4)
    parser.add_argument("--initial-beta", type=float, default=.9)
    parser.add_argument("--lr", type=float, default=.01)
    parser.add_argument("--radius", type=float, default=.2)
    parser.add_argument("--optimizer-seed", type=int, default=233)
    parser.add_argument("--control-tolerance", type=float, default=1e-6)
    a = parser.parse_args()
    rank = int(os.environ["RANK"])
    rows = choose_rows(a.data, a.samples)
    folder = a.output / f"rank{rank}"
    folder.mkdir(parents=True, exist_ok=False)
    probe_gpu()
    torch.cuda.set_device(0)
    from xfuser.core.distributed import (get_pp_group, get_pipeline_parallel_rank,
        get_classifier_free_guidance_rank, get_runtime_state, get_world_group,
        get_pipeline_parallel_world_size, get_classifier_free_guidance_world_size)
    try:
        with torch.no_grad():
            pipe = load_pipeline(a, rows)
        if (get_world_group().rank != rank or get_world_group().world_size != a.world
                or get_pipeline_parallel_world_size() != a.world // 2
                or get_classifier_free_guidance_world_size() != 2):
            raise RuntimeError("Unexpected CFG/PP world")
        cfg, stage = get_classifier_free_guidance_rank(), get_pipeline_parallel_rank()
        group = get_pp_group()
        if a.task == "train":
            train(a, pipe, rows, folder, rank, cfg, stage, group, get_runtime_state)
        else:
            infer(a, pipe, rows, folder, rank, cfg, stage, group)
    finally:
        if dist.is_initialized():
            get_runtime_state().destroy_distributed_env()


if __name__ == "__main__":
    main()
