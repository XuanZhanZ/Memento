#!/usr/bin/env python3
"""Eight-process SD1.5/SD2.1 directed KV-beta training, CFG2 x spatial4.

Teacher trajectory is native and detached; student attention partitions queries
and KV by height stripe. Non-self-attention operations are intentionally
replicated within each spatial group. Only local destination beta is optimized.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import time

import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F

import single_reference as ref
from pair_core import PairScores, PairKVProcessor, token_slice, assemble_export


def canonical(value):
    if isinstance(value, dict):
        return {k: sorted(v) if k == '_use_default_values' and isinstance(v, list)
                else canonical(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [canonical(v) for v in value]
    return value


def world_sum(value, device):
    tensor = torch.tensor(float(value), dtype=torch.float64, device=device)
    dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    return tensor.item()


def check_gpu_ownership():
    from memento_runtime import probe_gpu
    return probe_gpu(allow_own=True)


class PairTrainer(ref.BetaTrainer):
    def __init__(self, unet, timesteps, spatial_group, *, warmup_steps=1,
                 initial_beta=.95, learning_rate=.01, lambda_beta=1e-4,
                 cache_device='cpu', grad_clip=1.0, control_only=False, on_record=None, native_branch_control=False, dense_query_reference=True, frames=14):
        self.unet = unet
        self.device = next(unet.parameters()).device
        self.rank = dist.get_rank();self.frames=frames
        self.spatial_size = dist.get_world_size(spatial_group)
        self.world_size = dist.get_world_size()
        self.cfg_branch, self.spatial_rank = divmod(self.rank, self.spatial_size)
        self.spatial_group = spatial_group
        self.timesteps = [float(t) for t in timesteps]
        self.layers = ref.find_attention_layers(unet, 'spatial')
        self.names = [name for name, _ in self.layers]
        self.betas = PairScores(len(timesteps), len(self.layers), warmup_steps, initial_beta, self.device, spatial_size=self.spatial_size)
        self.optimizer = torch.optim.Adam([p for p in self.betas.parameters() if p.requires_grad],
                                          lr=learning_rate)
        self.scaler = torch.amp.GradScaler('cuda', enabled=self.device.type == 'cuda'
            and next(unet.parameters()).dtype == torch.float16)
        self.lambda_beta, self.grad_clip = lambda_beta, grad_clip
        self.cache_device = torch.device(cache_device)
        self.control_only, self.force_fresh = control_only, control_only
        self.native_branch_control = native_branch_control
        self.dense_query_reference = dense_query_reference
        self.on_record = on_record
        self.mode, self.active = 'idle', False
        self.previous, self.current = {}, {}
        self.global_updates, self.update_counts = 0, [0] * len(timesteps)
        self.handles, self.processors = [], []
        unet.requires_grad_(False)
        self.original_forward = unet.forward
        for index, (_, module) in enumerate(self.layers):
            self.processors.append((module, module.processor))
            module.set_processor(PairKVProcessor(module.processor, self, index))
            for kv_index, projection in enumerate([module.to_k, module.to_v]):
                def capture(_module, _args, output, layer=index, kv=kv_index):
                    if self.mode == 'teacher' and self.capture:
                        if output.ndim != 3 or output.shape[0] != 2*self.frames:
                            raise RuntimeError('Teacher must execute batch1 with two CFG branches')
                        local = token_slice(output[self.cfg_branch*self.frames:(self.cfg_branch+1)*self.frames], self.spatial_rank, self.spatial_size)
                        entry = self.current.setdefault(layer, [None, None])
                        if entry[kv] is not None:
                            raise RuntimeError('Duplicate teacher projection capture')
                        entry[kv] = local.detach().to(self.cache_device, copy=True)
                self.handles.append(projection.register_forward_hook(capture))
        unet.forward = self._forward

    def close(self):
        self.unet.forward = self.original_forward
        for handle in self.handles:
            handle.remove()
        for module, processor in self.processors:
            module.set_processor(processor)
        self.handles.clear()
        self.previous.clear()
        self.current.clear()

    def branch_inputs(self, args, kwargs):
        # Keep native CFG batch2 GEMM/SDPA shapes, including every video frame.
        # Only one CFG branch/destination contributes to this rank's loss.
        args=list(args);kwargs=dict(kwargs)
        if 'sample' in kwargs: kwargs['sample']=kwargs['sample'].detach().requires_grad_(True)
        else: args[0]=args[0].detach().requires_grad_(True)
        return args,kwargs

    def _forward(self, *args, **kwargs):
        if not self.active:
            return self.original_forward(*args, **kwargs)
        index = self.step_index
        actual = kwargs.get('timestep', args[1] if len(args) > 1 else None)
        actual = float(actual.item() if torch.is_tensor(actual) else actual)
        if index >= len(self.timesteps) or abs(actual - self.timesteps[index]) > 1e-4:
            raise RuntimeError('Unexpected teacher timestep')
        self.current = {}
        self.capture = index + 1 in self.selected
        self.mode = 'teacher'
        ref.synchronize(self.device)
        started = time.perf_counter()
        with torch.no_grad():
            teacher = self.original_forward(*args, **kwargs)
        ref.synchronize(self.device)
        teacher_seconds = time.perf_counter() - started
        self.teacher_seconds += teacher_seconds
        if self.capture:
            if len(self.current) != len(self.layers) or any(None is v for kv in self.current.values() for v in kv):
                raise RuntimeError('Incomplete teacher KV capture')
            self.current = {k: torch.stack(v) for k, v in self.current.items()}
        if index in self.selected:
            self.mode = 'student'
            branch_args, branch_kwargs = self.branch_inputs(args, kwargs)
            reference = ref.prediction(teacher).detach()[self.cfg_branch:self.cfg_branch + 1]
            matched_control_reference = reference
            native_cfg_split_error = 0.0
            if self.control_only and self.native_branch_control:
                # Native FP16 batch2 -> batch1 drift is independently measured,
                # without beta or spatial communication. Keep the teacher
                # trajectory and every training target exactly unchanged.
                self.mode = 'native_branch_control'
                with torch.no_grad():
                    matched_control_reference = ref.prediction(self.original_forward(*branch_args, **branch_kwargs)).detach()
                native_cfg_split_error = float((matched_control_reference.float()-reference.float()).abs().max())
                self.mode = 'student'

            if reference.shape[4] % self.spatial_size:
                raise RuntimeError('Output height must divide into four equal stripes')
            target = reference.chunk(self.spatial_size, dim=4)[self.spatial_rank]
            forward_seconds = backward_seconds = 0.0
            parameter = self.betas.logits[index]
            grad_norm = delta = nonzero = None
            for retry in range(17):
                self.optimizer.zero_grad(set_to_none=True)
                started = time.perf_counter()
                with torch.set_grad_enabled(self.training and not self.control_only):
                    student = ref.prediction(self.original_forward(*branch_args, **branch_kwargs))
                    local = student[self.cfg_branch:self.cfg_branch+1].chunk(self.spatial_size, dim=4)[self.spatial_rank]
                    local_mse = F.mse_loss(local.float(), target.float())
                    penalty = self.betas.row(index).square().mean()
                    # Eight equally sized rank/CFG shards; backward collectives SUM.
                    loss = (local_mse + self.lambda_beta * penalty) / self.world_size
                ref.synchronize(self.device)
                forward_seconds += time.perf_counter() - started
                finite_loss = world_sum(bool(torch.isfinite(loss)), self.device)
                if finite_loss != self.world_size:
                    raise FloatingPointError('Nonfinite loss on at least one rank')
                used_scale = self.scaler.get_scale()
                if self.control_only or not self.training:
                    break
                before = parameter.detach().clone()
                started = time.perf_counter()
                with torch.enable_grad():
                    scaled = self.scaler.scale(loss)
                scaled.backward()
                self.scaler.unscale_(self.optimizer)
                local_finite = parameter.grad is not None and bool(torch.isfinite(parameter.grad).all())
                if world_sum(local_finite, self.device) != self.world_size:
                    if not self.scaler.is_enabled() or retry == 16:
                        raise FloatingPointError('Missing/nonfinite directed beta gradients')
                    self.scaler.update(new_scale=used_scale / 2)
                    ref.synchronize(self.device)
                    backward_seconds += time.perf_counter() - started
                    del student, local, local_mse, penalty, loss, scaled
                    continue
                grad_norm = float(parameter.grad.norm())
                nonzero = int(torch.count_nonzero(parameter.grad))
                if self.grad_clip:
                    nn.utils.clip_grad_norm_([parameter], self.grad_clip, error_if_nonfinite=True)
                self.scaler.step(self.optimizer)
                self.scaler.update()
                ref.synchronize(self.device)
                backward_seconds += time.perf_counter() - started
                delta = float((parameter.detach() - before).abs().max())
                self.global_updates += 1
                self.update_counts[index] += 1
                del scaled
                break
            original_teacher_error = float((student.detach()[self.cfg_branch:self.cfg_branch+1].float() - reference.float()).abs().max())
            full_error = float((student.detach()[self.cfg_branch:self.cfg_branch+1].float() - matched_control_reference.float()).abs().max()) if self.control_only else original_teacher_error
            record = dict(rank=self.rank, cfg_branch=self.cfg_branch, destination=self.spatial_rank,
                sources=[s for s in range(self.spatial_size) if s != self.spatial_rank], phase='all_fresh_control' if self.control_only else 'train',
                update=self.global_updates, step_index=index, timestep=actual,
                local_mse=float(local_mse.detach()), global_mse=world_sum(float(local_mse.detach()), self.device)/self.world_size,
                beta_penalty=float(penalty.detach()), grad_norm=grad_norm, nonzero_gradient_entries=nonzero,
                nonzero_gradient_layers=None if parameter.grad is None else int((parameter.grad.abs().sum(-1)>0).sum()),
                per_peer_gradient_norm=None if parameter.grad is None else parameter.grad.norm(dim=0).tolist(),
                logit_delta_linf=delta, loss_scale=used_scale, gradient_retries=retry,
                full_branch_max_abs_error=full_error, original_batch2_teacher_max_abs_error=original_teacher_error, native_cfg_split_max_abs_error=native_cfg_split_error, control_reference="native_same_CFG_batch1" if self.control_only and self.native_branch_control else "original_native_batch2_branch", teacher_seconds=teacher_seconds,
                student_forward_seconds=forward_seconds, backward_update_seconds=backward_seconds,
                beta_mean=float(self.betas.row(index).detach().mean()))
            if self.control_only and full_error > (2e-5 if reference.dtype == torch.float32 else .05):
                raise RuntimeError('All-fresh control differs excessively from matched native reference; '+str(record))
            if self.lambda_beta == 0 and self.training and not self.control_only and not (grad_norm and delta):
                raise RuntimeError('Data-only beta update has zero gradient or no parameter change')
            self.records.append(record)
            if self.on_record:
                self.on_record(record)
            del student, local, local_mse, penalty, loss, reference, target, branch_args, branch_kwargs
        self.mode = 'idle'
        self.previous = self.current
        self.current = {}
        self.step_index += 1
        if self.stop_early and index == max(self.selected):
            raise ref.TrajectoryComplete()
        return teacher


def save_boundary(folder, trainer, metadata, completed):
    boundary = folder / 'checkpoints' / f'sample_{completed:06d}'
    boundary.mkdir(parents=True, exist_ok=True)
    path = boundary / f'rank{trainer.rank}.pt'
    ref.save_checkpoint(path, trainer, metadata, completed)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    hashes = [None] * dist.get_world_size()
    dist.all_gather_object(hashes, digest)
    commit = dict(completed_samples=completed, rank_sha256=hashes,
                  metadata_sha256=hashlib.sha256(json.dumps(metadata, sort_keys=True).encode()).hexdigest())
    ref.atomic_json(boundary / 'commit.json', commit)
    ref.atomic_json(folder / 'latest.json', dict(boundary=str(boundary.relative_to(folder)), **commit))
    dist.barrier()


def export(folder, trainer, metadata):
    local = trainer.betas.values().detach()
    rows = [torch.empty_like(local) for _ in range(dist.get_world_size())]
    dist.all_gather(rows, local)
    beta = assemble_export(rows).cpu()
    torch.save(beta, folder / 'beta_pair.pt')
    ref.atomic_json(folder / 'beta_pair.json', dict(metadata=metadata,
        axes=['step','layer','cfg_branch','destination_spatial_rank','source_spatial_rank'],
        cfg_branches=['unconditional','conditional'], beta=beta.tolist(),
        reuse_score=(1-beta).tolist(),
        note='beta is the fresh-KV coefficient; lower beta means stronger reuse. Diagonal is fixed fresh=1.'))


def main():
    extra = argparse.ArgumentParser(add_help=False)
    extra.add_argument('--control-only', action='store_true')
    extra.add_argument('--collective-timeout', type=int, default=180)
    extra.add_argument('--resume-boundary', type=Path)
    extras, remaining = extra.parse_known_args()
    args = ref.parse_args(remaining)
    if args.model != 'svd' or args.mode != 'all' or args.resume or args.validation_samples:
        raise ValueError('Use SVD with all-step training; resume using --resume-boundary')
    world=int(os.environ.get('WORLD_SIZE','0')); spatial=world//2
    if world not in (4,8):
        raise ValueError('Run exactly eight processes: CFG2 x spatial4, one process per server')
    from memento_runtime import cpu_affinity
    affinity_audit=cpu_affinity()
    torch.set_num_threads(8);torch.set_num_interop_threads(1)
    check_gpu_ownership()
    torch.cuda.set_device(int(os.environ.get('LOCAL_RANK', '0')))
    device = torch.device('cuda', int(os.environ.get('LOCAL_RANK', '0')))
    dist.init_process_group('nccl', timeout=datetime.timedelta(seconds=extras.collective_timeout))
    rank = dist.get_rank()
    groups = [dist.new_group(list(range(spatial))), dist.new_group(list(range(spatial,world)))]
    spatial_group = groups[rank // spatial]
    if (args.steps,args.height,args.width,args.frames,args.svd_attention,args.scheduler)!=(25,576,1024,14,'spatial','pretrained'):raise ValueError('Require SVD14,25steps,576x1024,spatial KV,pretrained scheduler')
    rows = ref.read_samples(args)
    for row in rows:row['image_sha256']=hashlib.sha256(Path(row['condition']).read_bytes()).hexdigest()
    if args.output.exists() and not extras.resume_boundary:
        raise FileExistsError('Use a new rank output; no implicit overwrite')
    args.output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    start = time.perf_counter()
    pipe, variant = ref.load_pipeline(args)
    # No final VAE decode; native teacher alone drives every scheduler update.
    metadata = dict(reconstruction='svd-native-cfg2-spatial-width-directional-kv-v1',
        control_only=extras.control_only,
        student_attention_execution='native batch2 x14frames QKV/SDPA; selected CFG branch directional width KV mixture and local output gradient; redundant training numerical reference, not inference backend',
        layout=f'cfg2_spatial{spatial}_attention_only', cfg_branches=['unconditional','conditional'],
        spatial_partition='width stripes within each frame; temporal attention native and replicated',
        replicated_operations=['conv','groupnorm','cross_attention','temporal_attention','mlp'],
        score_definition='fresh KV coefficient; reuse_score=1-beta; local diagonal fixed fresh',
        cache_reference='previous teacher step KV; detached, no cross-timestep backward',
        input_manifest_sha256=hashlib.sha256(args.data.read_bytes()).hexdigest() if args.data else None,
        dataset_sha256=hashlib.sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest(),
        timesteps=pipe.scheduler.timesteps.detach().cpu().tolist(),
        scheduler=type(pipe.scheduler).__name__, scheduler_config=dict(pipe.scheduler.config),
        model_config=dict(pipe.unet.config), variant=variant,
        training={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()
                  if k not in ['output','resume','resume_allow_implementation_change']},
        implementation_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        core_sha256=hashlib.sha256(Path(__file__).with_name('pair_core.py').read_bytes()).hexdigest())
    context = {}
    def on_record(record):
        with (args.output / 'updates.jsonl').open('a') as stream:
            stream.write(json.dumps(dict(context,**record))+'\n')
    trainer = PairTrainer(pipe.unet, metadata['timesteps'], spatial_group,
        warmup_steps=args.warmup_steps, initial_beta=args.initial_beta,
        learning_rate=args.learning_rate, lambda_beta=args.lambda_beta, grad_clip=args.grad_clip,
        cache_device='cpu' if args.cache_device=='auto' else args.cache_device,
        control_only=extras.control_only, on_record=on_record, native_branch_control=False)
    metadata['layers'] = trainer.names
    metadata=canonical(json.loads(json.dumps(metadata,default=str)))
    fingerprints = [None]*world
    digest = hashlib.sha256(json.dumps(metadata,sort_keys=True).encode()).hexdigest()
    dist.all_gather_object(fingerprints,digest)
    if len(set(fingerprints)) != 1:
        raise RuntimeError('Ranks disagree on source/model config/data/timestep metadata')
    metadata=json.loads(json.dumps(metadata,default=str))
    completed=0
    try:
        if extras.resume_boundary:
            boundary=extras.resume_boundary
            commit=json.loads((boundary/'commit.json').read_text())
            path=boundary/f'rank{rank}.pt'
            if hashlib.sha256(path.read_bytes()).hexdigest()!=commit['rank_sha256'][rank]:
                raise ValueError('Checkpoint shard SHA does not match committed boundary')
            completed=ref.load_checkpoint(path,trainer,metadata)
            if completed!=commit['completed_samples']:
                raise ValueError('Checkpoint sample boundary mismatch')
            for path in [args.output/'updates.jsonl',args.output/'sample_times.jsonl']:
                if path.exists():
                    kept=[s for s in path.read_text().splitlines() if json.loads(s)['sample_pass']<completed]
                    path.write_text('\n'.join(kept)+('\n' if kept else ''))
        ref.atomic_json(args.output/'config.json',metadata)
        ref.atomic_json(args.output/'samples.json',rows)
        ref.atomic_json(args.output/'environment.json',dict(rank=rank,torch=torch.__version__,
            python=os.sys.executable,affinity_audit=affinity_audit,gpu=torch.cuda.get_device_name(),hostname=os.uname().nodename))
        if args.data:
            (args.output/'input_manifest.jsonl').write_bytes(args.data.read_bytes())
        eligible=list(range(args.warmup_steps,len(trainer.timesteps)))
        print('PAIR_TRAIN_READY',rank,'layers',len(trainer.names),'shape',
              [len(trainer.timesteps),len(trainer.names),2,spatial,spatial],flush=True)
        for sample_pass in range(completed,args.samples*args.epochs):
            check_gpu_ownership()
            epoch,sample_index=divmod(sample_pass,args.samples)
            row=rows[sample_index]
            context.update(sample_pass=sample_pass,sample_id=row.get('sample_id',str(sample_index)),
                           seed=row['seed']+epoch*1_000_003)
            result=trainer.run(lambda:ref.generate_sample(pipe,args,row,epoch),eligible,
                               training=not extras.control_only)
            ref.atomic_json(args.output/'progress.json',dict(**context,completed_samples=sample_pass+1,
                seconds=result['seconds'],updates=trainer.global_updates,
                peak_allocated_gib=torch.cuda.max_memory_allocated()/1024**3))
            with (args.output/'sample_times.jsonl').open('a') as f:
                f.write(json.dumps(dict(context,seconds=result['seconds'],updates=len(result['records'])))+'\n')
            completed=sample_pass+1
            print('SAMPLE_PASS',rank,completed,args.samples*args.epochs,result['seconds'],flush=True)
            if completed%args.save_every==0 or completed==args.samples*args.epochs:
                save_boundary(args.output,trainer,metadata,completed)
        export(args.output,trainer,metadata)
        if any(p.requires_grad or p.grad is not None for p in pipe.unet.parameters()):
            raise RuntimeError('Base model is not completely frozen')
        ref.atomic_json(args.output/'summary.json',dict(completed_samples=completed,
            updates=trainer.global_updates,updates_per_step=trainer.update_counts,
            rank=rank,seconds=time.perf_counter()-start,control_only=extras.control_only,
            base_weights_frozen=True,beta_shape=[len(trainer.timesteps),len(trainer.names),2,spatial,spatial],
            generalization_and_hard_gate_quality='not yet established'))
        print('PAIR_TRAIN_COMPLETE',rank,flush=True)
    finally:
        trainer.close()
        dist.destroy_process_group()


if __name__=='__main__':
    main()
