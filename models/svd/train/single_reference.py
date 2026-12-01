#!/usr/bin/env python3
"""Single-device timestep-dependent attention-beta training.

Uses the installed Diffusers pipeline for the unmodified teacher trajectory.
Only the selected timestep's attention logits are optimized. No base weights,
distributed wrappers, KV communication, or final image/video decoding are used.

"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import math
from pathlib import Path
import random
import statistics
import sys
import time

import torch
from torch import nn
from torch.nn import functional as F


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def prediction(output):
    if isinstance(output, torch.Tensor):
        return output
    return output[0] if isinstance(output, tuple) else output.sample


def find_attention_layers(unet, svd_attention="all"):
    """Match attn1 in named_modules order, as in the legacy router loader."""
    result = []
    for name, module in unet.named_modules():
        if name.split(".")[-1] != "attn1":
            continue
        if not all(hasattr(module, key) for key in ("to_q", "to_k", "to_v")):
            continue
        if getattr(module, "is_cross_attention", False):
            continue
        temporal = "temporal_transformer_blocks" in name
        if svd_attention == "spatial" and temporal:
            continue
        if svd_attention == "temporal" and not temporal:
            continue
        result.append((name, module))
    if not result:
        raise ValueError("No self-attention attn1 modules found; check model/attention selection")
    return result


class BetaScores(nn.Module):
    def __init__(self, steps, layers, warmup_steps=1, initial_beta=0.95, device="cpu"):
        super().__init__()
        if not 1 <= warmup_steps < steps or not 0 < initial_beta < 1:
            raise ValueError("Require 1 <= warmup_steps < actual steps and 0 < initial_beta < 1")
        self.warmup_steps = warmup_steps
        initial = math.log(initial_beta / (1 - initial_beta))
        # Separate parameters prevent Adam momentum from changing unselected rows.
        self.logits = nn.ParameterList([
            nn.Parameter(torch.full((layers,), initial, device=device, dtype=torch.float32),
                         requires_grad=index >= warmup_steps)
            for index in range(steps)
        ])

    def row(self, index):
        if index < self.warmup_steps:
            return torch.ones_like(self.logits[index])
        return self.logits[index].sigmoid()

    def values(self):
        return torch.stack([self.row(i) for i in range(len(self.logits))])


class TrajectoryComplete(Exception):
    """Internal control flow: random-timestep work ends after the target update."""


class BetaTrainer:
    """Intercept teacher UNet calls without reimplementing pipeline conditioning.

    Hooks store detached teacher attention outputs from the immediately previous
    call. Student hooks interpolate attention outputs, not KV tensors. The teacher
    prediction alone advances the scheduler, so the reference trajectory remains
    independent of beta. Hooks stay in student mode through checkpoint recompute.
    """

    def __init__(self, unet, timesteps, *, warmup_steps=1, initial_beta=0.95,
                 learning_rate=0.01, lambda_beta=1e-4, loss_reduction="mean",
                 cache_device="cpu", svd_attention="all", grad_clip=1.0,
                 on_record=None):
        self.unet = unet
        self.device = next(unet.parameters()).device
        self.timesteps = [float(t) for t in timesteps]
        self.layers = find_attention_layers(unet, svd_attention)
        self.names = [name for name, _ in self.layers]
        self.betas = BetaScores(len(timesteps), len(self.layers), warmup_steps,
                                initial_beta, self.device)
        self.optimizer = torch.optim.Adam(
            [p for p in self.betas.parameters() if p.requires_grad], lr=learning_rate)
        self.lambda_beta = lambda_beta
        self.loss_reduction = loss_reduction
        self.grad_clip = grad_clip
        self.cache_device = torch.device(cache_device)
        self.on_record = on_record
        self.scaler = torch.amp.GradScaler(
            "cuda", enabled=self.device.type == "cuda" and next(unet.parameters()).dtype == torch.float16)
        unet.requires_grad_(False)
        self.original_forward = unet.forward
        self.mode = "idle"
        self.active = False
        self.previous = {}
        self.current = {}
        self.global_updates = 0
        self.update_counts = [0] * len(timesteps)
        self.handles = [module.register_forward_hook(self._make_hook(index), with_kwargs=True)
                        for index, (_, module) in enumerate(self.layers)]
        unet.forward = self._forward

    def close(self):
        self.unet.forward = self.original_forward
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        self.previous.clear()
        self.current.clear()

    def _make_hook(self, index):
        def hook(module, args, kwargs, output):
            if self.mode == "idle":
                return output
            if not isinstance(output, torch.Tensor):
                raise TypeError(f"Unsupported attention output at {self.names[index]}")
            # Most transformer attn1 blocks add residuals outside Attention. For
            # Attention's internal residual variant preserve the CURRENT residual.
            residual = None
            if getattr(module, "residual_connection", False):
                hidden = args[0] if args else kwargs["hidden_states"]
                residual = hidden / getattr(module, "rescale_output_factor", 1.0)
            branch = output if residual is None else output - residual
            if self.mode == "teacher":
                if self.capture:
                    if index in self.current:
                        raise RuntimeError("An attention module ran twice in one teacher call")
                    self.current[index] = branch.detach().to(self.cache_device, copy=True)
                return output
            cached = self.previous.get(index)
            if cached is None or cached.shape != branch.shape:
                raise RuntimeError(f"Missing or incompatible previous-step cache: {self.names[index]}")
            beta = self.betas.row(self.step_index)[index].to(branch.dtype)
            mixed = beta * branch + (1 - beta) * cached.to(branch.device, dtype=branch.dtype)
            return mixed if residual is None else mixed + residual
        return hook

    def _forward(self, *args, **kwargs):
        if not self.active:
            return self.original_forward(*args, **kwargs)
        index = self.step_index
        timestep = kwargs.get("timestep", args[1] if len(args) > 1 else None)
        actual = float(timestep.detach().item() if torch.is_tensor(timestep) else timestep)
        if index >= len(self.timesteps) or not math.isclose(actual, self.timesteps[index], abs_tol=1e-4):
            raise RuntimeError("Pipeline timestep schedule changed; rebuild beta rows from actual scheduler.timesteps")
        self.current = {}
        self.capture = index + 1 in self.selected
        self.mode = "teacher"
        synchronize(self.device)
        start = time.perf_counter()
        with torch.no_grad():
            teacher = self.original_forward(*args, **kwargs)
        synchronize(self.device)
        teacher_seconds = time.perf_counter() - start
        self.teacher_seconds += teacher_seconds
        if self.capture and len(self.current) != len(self.layers):
            raise RuntimeError("Some selected attention modules were not executed in the teacher")
        if index in self.selected:
            self.mode = "student"
            forward_seconds = backward_seconds = 0.0
            grad_norm = delta = None
            used_scale = self.scaler.get_scale()
            for gradient_retries in range(17):
                self.optimizer.zero_grad(set_to_none=True)
                start = time.perf_counter()
                with torch.set_grad_enabled(self.training):
                    student = prediction(self.original_forward(*args, **kwargs))
                    reference = prediction(teacher).detach()
                    if self.training and not student.requires_grad:
                        raise RuntimeError("Student has no autograd graph; check checkpointing/grad mode")
                    mse = F.mse_loss(student.float(), reference.float(), reduction=self.loss_reduction)
                    penalty = self.betas.row(index).square().sum()
                    loss = mse + self.lambda_beta * penalty
                synchronize(self.device)
                forward_seconds += time.perf_counter() - start
                if not torch.isfinite(loss).item():
                    raise FloatingPointError(f"Nonfinite loss at timestep index {index}")
                if not self.training:
                    break
                parameter = self.betas.logits[index]
                before = parameter.detach().clone()
                used_scale = self.scaler.get_scale()
                start = time.perf_counter()
                # GradScaler's loss multiplication must also escape pipeline no_grad.
                with torch.enable_grad():
                    scaled_loss = self.scaler.scale(loss)
                scaled_loss.backward()
                self.scaler.unscale_(self.optimizer)
                if parameter.grad is None:
                    raise FloatingPointError("Beta gradient is missing")
                if not torch.isfinite(parameter.grad).all().item():
                    if not self.scaler.is_enabled() or gradient_retries == 16:
                        raise FloatingPointError("Nonfinite beta gradient after bounded loss-scale retries")
                    # unscale_ recorded overflow. update() backs off and resets
                    # its optimizer state; recompute the SAME position, never skip it.
                    self.scaler.update()
                    if self.scaler.get_scale() >= used_scale:
                        raise RuntimeError("GradScaler did not reduce scale after overflow")
                    synchronize(self.device)
                    backward_seconds += time.perf_counter() - start
                    del student, reference, mse, penalty, loss, scaled_loss
                    continue
                grad_norm = float(parameter.grad.norm().item())
                if self.grad_clip:
                    nn.utils.clip_grad_norm_([parameter], self.grad_clip, error_if_nonfinite=True)
                self.scaler.step(self.optimizer)
                self.scaler.update()
                synchronize(self.device)
                backward_seconds += time.perf_counter() - start
                delta = float((parameter.detach() - before).abs().max().item())
                self.global_updates += 1
                self.update_counts[index] += 1
                del scaled_loss
                break
            record = dict(phase="train" if self.training else "validation",
                          update=self.global_updates, step_index=index, timestep=actual,
                          mse=float(mse.detach().item()), beta_penalty=float(penalty.detach().item()),
                          loss=float(loss.detach().item()), grad_norm=grad_norm, logit_delta_linf=delta,
                          loss_scale=used_scale, gradient_retries=gradient_retries,
                          teacher_seconds=teacher_seconds, student_forward_seconds=forward_seconds,
                          backward_update_seconds=backward_seconds,
                          beta_mean=float(self.betas.row(index).detach().mean().item()))
            self.records.append(record)
            if self.on_record:
                self.on_record(record)
            del student, reference, mse, penalty, loss
        self.mode = "idle"
        self.previous = self.current
        self.current = {}
        self.step_index += 1
        if self.stop_early and index == max(self.selected):
            raise TrajectoryComplete()
        return teacher

    def run(self, generate, selected, *, training=True, stop_early=False):
        if torch.is_inference_mode_enabled():
            raise RuntimeError("Do not wrap beta training in torch.inference_mode()")
        selected = set(selected)
        if not selected or any(i < self.betas.warmup_steps or i >= len(self.timesteps) for i in selected):
            raise ValueError("Selected indices must be nonempty and outside the cache warmup prefix")
        self.selected = selected
        self.training = training
        self.stop_early = stop_early
        self.step_index = 0
        self.teacher_seconds = 0.0
        self.records = []
        self.active = True
        self.previous = {}
        synchronize(self.device)
        start = time.perf_counter()
        try:
            try:
                generate()
            except TrajectoryComplete:
                if not stop_early:
                    raise
            expected_calls = max(selected) + 1 if stop_early else len(self.timesteps)
            if self.step_index != expected_calls or len(self.records) != len(selected):
                raise RuntimeError("Pipeline did not execute the expected timestep/update count")
            synchronize(self.device)
            return dict(seconds=time.perf_counter() - start,
                        teacher_seconds=self.teacher_seconds, unet_calls=self.step_index,
                        records=list(self.records))
        finally:
            self.active = False
            self.mode = "idle"
            self.previous.clear()
            self.current.clear()


def atomic_json(path, value):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    temporary.replace(path)


def save_checkpoint(path, trainer, metadata, completed_samples):
    temporary = path.with_name(path.name + ".tmp")
    torch.save(dict(format_version=1, metadata=metadata,
                    beta_state={k: v.detach().cpu() for k, v in trainer.betas.state_dict().items()},
                    optimizer=trainer.optimizer.state_dict(), scaler=trainer.scaler.state_dict(),
                    global_updates=trainer.global_updates, update_counts=trainer.update_counts,
                    completed_samples=completed_samples), temporary)
    temporary.replace(path)


def comparable_metadata(metadata):
    # Diffusers stores defaulted config keys in an unordered set, serialized as
    # a list. Its order changes across Python processes and has no model meaning.
    result = dict(metadata)
    if "scheduler_config" in result:
        config = dict(result["scheduler_config"])
        if isinstance(config.get("_use_default_values"), list):
            config["_use_default_values"] = sorted(config["_use_default_values"])
        result["scheduler_config"] = config
    return result


def load_checkpoint(path, trainer, metadata, allow_implementation_change=False):
    saved = torch.load(path, map_location=trainer.device, weights_only=True)
    if saved.get("format_version") != 1:
        raise ValueError("Unsupported checkpoint format")
    if comparable_metadata(saved["metadata"]) != comparable_metadata(metadata):
        previous, current = comparable_metadata(saved["metadata"]), comparable_metadata(metadata)
        old_hash = previous.pop("implementation_sha256", None)
        new_hash = current.pop("implementation_sha256", None)
        if not (allow_implementation_change and old_hash and new_hash and previous == current):
            raise ValueError("Checkpoint configuration/dataset/layer names/timesteps do not match this run")
        trainer.resume_implementation_change = dict(previous_sha256=old_hash, current_sha256=new_hash,
            checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), completed_samples=saved["completed_samples"])
    if saved["metadata"].get("dataset_sha256") != metadata.get("dataset_sha256"):
        raise ValueError("Checkpoint configuration/dataset/layer names/timesteps do not match this run")
    trainer.betas.load_state_dict(saved["beta_state"])
    trainer.optimizer.load_state_dict(saved["optimizer"])
    trainer.scaler.load_state_dict(saved["scaler"])
    trainer.global_updates = saved["global_updates"]
    trainer.update_counts = saved["update_counts"]
    return saved["completed_samples"]


def export_scores(folder, trainer, metadata, indices=None):
    values = trainer.betas.values().detach().cpu()
    # Full export preserves chronological UNet-call order, including fixed warmup.
    torch.save(list(values.unbind()), folder / "routers_full.pt")
    atomic_json(folder / "routers_full.json", dict(metadata=metadata, beta=values.tolist(),
                note="Attention-output interpolation scores; legacy KV/min-max inference is not equivalent."))
    if indices is not None:
        if not indices or len(set(indices)) != len(indices) or any(i < 0 or i >= len(values) for i in indices):
            raise ValueError("Invalid export indices")
        torch.save([values[i] for i in indices], folder / "routers_selected.pt")
        atomic_json(folder / "routers_selected.json", dict(indices=indices,
                    timesteps=[trainer.timesteps[i] for i in indices], layers=trainer.names))


def read_samples(args):
    """A sample is a condition plus a noise seed; never an individual video frame."""
    single = args.input_image if args.model == "svd" else args.prompt
    if single is not None:
        conditions = [dict(condition=str(single)) for _ in range(args.samples)]
    elif args.image_dir is not None:
        paths = sorted(p for p in args.image_dir.iterdir()
                       if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"})
        conditions = [dict(condition=str(p.resolve())) for p in paths]
    else:
        source = args.data
        if source is None:
            if args.model == "svd":
                raise ValueError("SVD requires --image-dir, --input-image or --data")
            raise ValueError("Supply --data JSON/JSONL or --prompt")
        if source.suffix.lower() == ".jsonl":
            data = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines() if line.strip()]
        else:
            data = json.loads(source.read_text(encoding="utf-8"))
        if not isinstance(data, list):
            raise ValueError("Dataset must be a JSON list or JSONL records")
        conditions = []
        for row in data:
            key = "image" if args.model == "svd" else "prompt"
            condition = row if isinstance(row, str) else row[key]
            if not isinstance(condition, str) or not condition.strip():
                raise ValueError("Every sample condition must be a nonempty string")
            if args.model == "svd":
                path = Path(condition)
                condition = str((source.parent / path).resolve() if not path.is_absolute() else path)
            preserved = {k: row[k] for k in ("seed", "sample_id", "source_index", "image_sha256", "prompt_sha256")
                         if isinstance(row, dict) and k in row}
            conditions.append(dict(condition=condition, **preserved))
    if single is not None and args.offset:
        raise ValueError("--offset is only for datasets, not a repeated single condition")
    conditions = conditions[args.offset:args.offset + args.samples]
    if len(conditions) != args.samples:
        raise ValueError(f"Requested {args.samples} samples, but only {len(conditions)} are available; no silent repetition")
    for i, row in enumerate(conditions):
        row["seed"] = int(row.get("seed", args.seed + args.offset + i))
        if args.model == "svd" and not Path(row["condition"]).is_file():
            raise FileNotFoundError(row["condition"])
        expected = row.get("image_sha256" if args.model == "svd" else "prompt_sha256")
        if expected:
            actual = hashlib.sha256(Path(row["condition"]).read_bytes() if args.model == "svd"
                                    else row["condition"].encode()).hexdigest()
            if actual != expected:
                raise ValueError(f"Condition hash mismatch: {row.get('sample_id', i)}")
    return conditions


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=["sd", "sd15", "sd21", "sdxl", "svd"])
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--data", type=Path, help="JSON/JSONL prompts, or SVD image paths")
    inputs.add_argument("--prompt", help="Explicitly repeat one prompt with different noise seeds")
    inputs.add_argument("--image-dir", type=Path)
    inputs.add_argument("--input-image", type=Path, help="Explicitly repeat one condition image with different seeds")
    parser.add_argument("--samples", type=int, default=200)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--mode", choices=["all", "random"], default="all")
    parser.add_argument("--steps", type=int, help="Default: SD/SDXL 20; SVD 25")
    parser.add_argument("--warmup-steps", type=int, default=1, help="Initial UNet calls with beta fixed to 1")
    parser.add_argument("--height", type=int)
    parser.add_argument("--width", type=int)
    parser.add_argument("--frames", type=int, default=14)
    parser.add_argument("--dtype", choices=["float16", "bfloat16", "float32"], default="float16")
    parser.add_argument("--variant", choices=["auto", "none", "fp16", "fp32"], default="auto")
    parser.add_argument("--scheduler", choices=["pretrained", "ddim", "euler", "dpm-solver"], default="pretrained")
    parser.add_argument("--guidance-scale", type=float, help="SD 7.5, SDXL 5.0; not used for SVD")
    parser.add_argument("--svd-min-guidance", type=float, default=1.0)
    parser.add_argument("--svd-max-guidance", type=float, default=3.0)
    parser.add_argument("--fps", type=int, default=7)
    parser.add_argument("--motion-bucket-id", type=int, default=127)
    parser.add_argument("--noise-aug-strength", type=float, default=0.02)
    parser.add_argument("--svd-attention", choices=["all", "spatial", "temporal"], default="all")
    parser.add_argument("--forward-chunking", action="store_true", help="SVD feed-forward chunking")
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--cache-device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--initial-beta", type=float, default=0.95)
    parser.add_argument("--learning-rate", type=float, default=0.01)
    parser.add_argument("--lambda-beta", type=float, default=1e-4)
    parser.add_argument("--loss-reduction", choices=["mean", "sum"], default="mean")
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=233)
    parser.add_argument("--save-every", type=int, default=10, help="Save at completed sample boundaries")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--resume-allow-implementation-change", action="store_true",
                        help="Explicit recovery: allow only code hash to differ; all training/data metadata must match")
    parser.add_argument("--validation-samples", type=int, default=0,
                        help="Noise-held-out latent prediction MSE; same conditions, new seeds; no image quality claim")
    parser.add_argument("--export-indices", help="Optional comma-separated chronological rows for legacy export")
    args = parser.parse_args(argv)
    if args.resume_allow_implementation_change and not args.resume:
        parser.error("--resume-allow-implementation-change requires --resume")
    if args.steps is None:
        args.steps = 25 if args.model == "svd" else 20
    args.height = args.height or (576 if args.model == "svd" else 1024 if args.model == "sdxl" else 512)
    args.width = args.width or (1024 if args.model in {"svd", "sdxl"} else 512)
    if min(args.samples, args.epochs, args.steps, args.frames, args.save_every) < 1 or args.offset < 0:
        parser.error("Counts must be positive and offset nonnegative")
    if args.height % 8 or args.width % 8:
        parser.error("Height and width must be divisible by 8")
    if args.learning_rate <= 0 or args.lambda_beta < 0 or args.grad_clip < 0:
        parser.error("Require positive learning rate and nonnegative lambda/gradient clip")
    if args.validation_samples < 0 or args.validation_samples > args.samples:
        parser.error("validation-samples must be between 0 and samples")
    if args.model == "svd" and args.prompt is not None:
        parser.error("SVD uses image conditions, not --prompt")
    if args.model != "svd" and (args.input_image is not None or args.image_dir is not None):
        parser.error("Image condition options are for SVD")
    if args.model != "svd" and (args.svd_attention != "all" or args.forward_chunking):
        parser.error("SVD attention selection/forward chunking are only for SVD")
    return args


def enable_beta_checkpointing(unet):
    import diffusers
    from torch.utils.checkpoint import checkpoint
    if "gradient_checkpointing_func" in inspect.signature(unet.enable_gradient_checkpointing).parameters:
        def checkpoint_function(module, *inputs):
            return checkpoint(module, *inputs, use_reentrant=False)
        unet.enable_gradient_checkpointing(gradient_checkpointing_func=checkpoint_function)
    elif diffusers.__version__ == "0.24.0" and int(torch.__version__.split(".")[0]) >= 2:
        # Audited SD/SDXL/SVD 0.24 blocks already pass use_reentrant=False on
        # PyTorch >= 1.11. Reuse the verified server stack without modifying it.
        unet.enable_gradient_checkpointing()
        # SVD 0.24 checkpoints its ResNets, but not the much larger spatial/
        # temporal transformer graphs. Explicitly cover those entire modules.
        for module in unet.modules():
            if type(module).__name__ == "TransformerSpatioTemporalModel":
                original_forward = module.forward
                def checkpoint_transformer(*inputs, _forward=original_forward, **kwargs):
                    if torch.is_grad_enabled():
                        return checkpoint(_forward, *inputs, use_reentrant=False, **kwargs)
                    return _forward(*inputs, **kwargs)
                module.forward = checkpoint_transformer
    else:
        raise RuntimeError("Checkpointing requires custom-checkpoint support or audited Diffusers 0.24.0 with PyTorch >= 2")
    unet.train()
    for module in unet.modules():
        if isinstance(module, nn.Dropout):
            module.eval()


def load_pipeline(args):
    import diffusers
    if not (args.model_dir / "model_index.json").is_file():
        raise FileNotFoundError(args.model_dir / "model_index.json")
    variant = None if args.variant in {"auto", "none"} else args.variant
    if args.variant == "auto":
        for candidate in (None, "fp16", "fp32"):
            suffix = "" if candidate is None else "." + candidate
            name = f"diffusion_pytorch_model{suffix}.safetensors"
            if any((args.model_dir / "unet" / n).is_file() for n in (name, name + ".index.json")):
                variant = candidate
                break
        else:
            raise FileNotFoundError("Cannot detect UNet safetensors variant")
    options = dict(torch_dtype=getattr(torch, args.dtype), use_safetensors=True, local_files_only=True)
    if variant is not None:
        options["variant"] = variant
    if args.model == "sdxl":
        options["add_watermarker"] = False
    elif args.model != "svd":
        options.update(safety_checker=None, requires_safety_checker=False)
    cls = getattr(diffusers, "StableVideoDiffusionPipeline" if args.model == "svd"
                  else "StableDiffusionXLPipeline" if args.model == "sdxl" else "StableDiffusionPipeline")
    pipe = cls.from_pretrained(str(args.model_dir), **options).to("cuda")
    for component in pipe.components.values():
        if isinstance(component, nn.Module):
            component.requires_grad_(False).eval()
    if args.scheduler != "pretrained":
        scheduler_class = getattr(diffusers, {"ddim": "DDIMScheduler", "euler": "EulerDiscreteScheduler",
                                             "dpm-solver": "DPMSolverMultistepScheduler"}[args.scheduler])
        if args.model == "svd":
            raise ValueError("SVD must use its pretrained scheduler")
        pipe.scheduler = scheduler_class.from_config(pipe.scheduler.config)
    if args.forward_chunking:
        pipe.unet.enable_forward_chunking()
    if args.gradient_checkpointing:
        # Non-reentrant checkpointing preserves gradients to beta even though
        # the UNet's input tensors and base weights do not require gradients.
        enable_beta_checkpointing(pipe.unet)
    pipe.set_progress_bar_config(disable=True)
    pipe.scheduler.set_timesteps(args.steps, device="cuda")
    return pipe, variant


def generate_sample(pipe, args, row, epoch=0, validation=False):
    seed = row["seed"] + epoch * 1_000_003 + (1_000_000_007 if validation else 0)
    generator = torch.Generator(device="cuda").manual_seed(seed)
    options = dict(num_inference_steps=args.steps, height=args.height, width=args.width,
                   generator=generator, output_type="latent")
    if args.model == "svd":
        from PIL import Image
        with Image.open(row["condition"]) as image:
            image = image.convert("RGB").resize((args.width, args.height), Image.Resampling.LANCZOS)
        options.update(image=image, num_frames=args.frames, fps=args.fps,
                       motion_bucket_id=args.motion_bucket_id, noise_aug_strength=args.noise_aug_strength,
                       min_guidance_scale=args.svd_min_guidance, max_guidance_scale=args.svd_max_guidance)
    else:
        options.update(prompt=row["condition"], guidance_scale=args.guidance_scale
                       if args.guidance_scale is not None else 5.0 if args.model == "sdxl" else 7.5)
    # Pipeline no_grad decorators are fine: BetaTrainer explicitly enables the
    # student graph. inference_mode would prevent that and is deliberately absent.
    pipe(**options)


def main(argv=None):
    args = parse_args(argv)
    if not torch.cuda.is_available():
        raise RuntimeError("This entry point requires a CUDA GPU; CPU tiny-model tests are separate")
    rows = read_samples(args)
    if args.output.exists() and not args.resume:
        raise FileExistsError("Output exists; use a new directory or --resume checkpoint.pt")
    args.output.mkdir(parents=True, exist_ok=True)
    wall_start = time.perf_counter()
    torch.manual_seed(args.seed)
    pipe, variant = load_pipeline(args)
    synchronize(torch.device("cuda"))
    load_seconds = time.perf_counter() - wall_start
    import diffusers
    cache_device = args.cache_device if args.cache_device != "auto" else "cpu" if args.model == "svd" else "cuda"
    training_config = {key: value for key, value in vars(args).items()
                       if key not in {"output", "resume", "resume_allow_implementation_change", "save_every", "validation_samples", "export_indices"}}
    training_config = json.loads(json.dumps(training_config, default=str))
    metadata = dict(reconstruction="teacher-attention-output-interpolation-v1",
                    implementation_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    training=training_config, model_dir=str(args.model_dir.resolve()), variant=variant,
                    scheduler=type(pipe.scheduler).__name__,
                    scheduler_config=json.loads(json.dumps(dict(pipe.scheduler.config), default=str)),
                    timesteps=pipe.scheduler.timesteps.detach().cpu().tolist(),
                    requested_steps=args.steps, actual_unet_calls=len(pipe.scheduler.timesteps),
                    cache_device=cache_device,
                    input_manifest_sha256=hashlib.sha256(args.data.read_bytes()).hexdigest() if args.data else None,
                    dataset_sha256=hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest())
    context = {}
    log_path = args.output / "updates.jsonl"
    def on_record(record):
        with log_path.open("a", encoding="utf-8") as log:
            log.write(json.dumps(dict(context, **record), ensure_ascii=False) + "\n")
    trainer = BetaTrainer(pipe.unet, metadata["timesteps"], warmup_steps=args.warmup_steps,
                          initial_beta=args.initial_beta, learning_rate=args.learning_rate,
                          lambda_beta=args.lambda_beta, loss_reduction=args.loss_reduction,
                          cache_device=cache_device, svd_attention=args.svd_attention,
                          grad_clip=args.grad_clip, on_record=on_record)
    metadata["layers"] = trainer.names
    completed = 0
    sample_times = []
    try:
        if args.resume:
            completed = load_checkpoint(args.resume, trainer, metadata, args.resume_allow_implementation_change)
            if hasattr(trainer, "resume_implementation_change"):
                atomic_json(args.output / "implementation_migration.json", trainer.resume_implementation_change)
            # A crash may have logged work after the last saved sample boundary.
            for path in (log_path, args.output / "sample_times.jsonl"):
                if path.exists():
                    retained = [line for line in path.read_text().splitlines()
                                if json.loads(line).get("sample_pass", completed) < completed]
                    path.write_text("\n".join(retained) + ("\n" if retained else ""), encoding="utf-8")
        atomic_json(args.output / "config.json", metadata)
        atomic_json(args.output / "samples.json", rows)
        if args.data:
            (args.output / ("input_manifest" + args.data.suffix)).write_bytes(args.data.read_bytes())
        print(json.dumps(dict(model=args.model, requested_steps=args.steps,
              actual_unet_calls=len(trainer.timesteps), layers=len(trainer.names),
              trainable_positions=len(trainer.timesteps) - args.warmup_steps,
              mode=args.mode, resumed_samples=completed, cache_device=cache_device,
              torch=torch.__version__, diffusers=diffusers.__version__, diffusers_path=diffusers.__file__),
              ensure_ascii=False), flush=True)
        eligible = list(range(args.warmup_steps, len(trainer.timesteps)))
        total = args.samples * args.epochs
        torch.cuda.reset_peak_memory_stats()
        for sample_pass in range(completed, total):
            epoch, sample_index = divmod(sample_pass, args.samples)
            row = rows[sample_index]
            context.update(sample_pass=sample_pass, sample_index=sample_index, epoch=epoch,
                           sample_id=row.get("sample_id", str(sample_index)), seed=row["seed"] + epoch * 1_000_003)
            selected = eligible if args.mode == "all" else [random.Random(args.seed + sample_pass).choice(eligible)]
            result = trainer.run(lambda: generate_sample(pipe, args, row, epoch), selected,
                                 stop_early=args.mode == "random")
            sample_times.append(result["seconds"])
            sample_record = dict(context, seconds=result["seconds"],
                                 teacher_seconds=result["teacher_seconds"],
                                 unet_calls=result["unet_calls"], updates=len(result["records"]),
                                 student_forward_seconds=sum(r["student_forward_seconds"] for r in result["records"]),
                                 backward_update_seconds=sum(r["backward_update_seconds"] for r in result["records"]))
            with (args.output / "sample_times.jsonl").open("a", encoding="utf-8") as sample_log:
                sample_log.write(json.dumps(sample_record) + "\n")
            completed = sample_pass + 1
            print(f"[{completed}/{total}] {len(result['records'])} updates, "
                  f"{result['seconds']:.3f}s, mse={result['records'][-1]['mse']:.6g}", flush=True)
            if completed % args.save_every == 0 or completed == total:
                save_checkpoint(args.output / "checkpoint.pt", trainer, metadata, completed)
        validation = []
        for index, row in enumerate(rows[:args.validation_samples]):
            context.update(sample_pass=total, sample_index=index, epoch=0,
                           sample_id=row.get("sample_id", str(index)), seed=row["seed"] + 1_000_000_007,
                           validation_seed_offset=1_000_000_007)
            result = trainer.run(lambda row=row: generate_sample(pipe, args, row, validation=True),
                                 eligible, training=False)
            validation.extend(result["records"])
        indices = [int(x) for x in args.export_indices.split(",")] if args.export_indices is not None else None
        export_scores(args.output, trainer, metadata, indices)
        mean = statistics.mean(sample_times) if sample_times else None
        steady = sample_times[1:] or sample_times
        steady_mean = statistics.mean(steady) if steady else None
        summary = dict(completed_samples=completed, unique_condition_count=len({r["condition"] for r in rows}),
                       sample_count=args.samples, epochs=args.epochs, optimizer_updates=trainer.global_updates,
                       updates_per_position=trainer.update_counts,
                       load_seconds=load_seconds, session_sample_seconds=sample_times,
                       mean_sample_seconds=mean, steady_mean_sample_seconds=steady_mean,
                       estimates_exclude_first_sample_warmup_and_fixed_costs=True,
                       estimated_500_sample_seconds=steady_mean * 500 if steady_mean else None,
                       estimated_2000_sample_seconds=steady_mean * 2000 if steady_mean else None,
                       validation_mean_mse=statistics.mean(r["mse"] for r in validation) if validation else None,
                       peak_allocated_gib=torch.cuda.max_memory_allocated() / 1024**3,
                       peak_reserved_gib=torch.cuda.max_memory_reserved() / 1024**3,
                       gpu=torch.cuda.get_device_name(0), torch_version=torch.__version__,
                       diffusers_version=diffusers.__version__, python=sys.executable,
                       session_wall_seconds=time.perf_counter() - wall_start,
                       converged="not established; fixed-workload training only")
        atomic_json(args.output / "summary.json", summary)
        print(f"Saved checkpoint, router scores, timings and summary to {args.output.resolve()}", flush=True)
    finally:
        trainer.close()


if __name__ == "__main__":
    main()
