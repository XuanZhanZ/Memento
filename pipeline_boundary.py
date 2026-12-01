"""Native xDiT internal latent boundary gates.

Training physically sends mixed activations; hard inference skips both endpoints
and returns an owned cached receive tensor. Ring feedback, context and sync
traffic retain the original xDiT protocol.
"""
from collections import defaultdict
from contextlib import contextmanager

import torch


class PipelineBoundary:
    def __init__(self, group, *, cfg, stage, pp, steps, mode, tape=None, gates=None, reuse=()):
        if mode not in ("teacher", "student", "infer"):
            raise ValueError("Invalid pipeline mode")
        self.group = group
        self.cfg, self.stage, self.pp, self.steps = cfg, stage, pp, steps
        self.mode = mode
        self.tape = {} if tape is None else tape
        self.gates = gates
        self.reuse = set(map(tuple, reuse))
        self.send_count, self.recv_count = defaultdict(int), defaultdict(int)
        self.cache = {}
        self.audit = defaultdict(int)

    def key(self, counts, boundary, patch):
        counts[patch] += 1  # one synchronous denoising step precedes patch step 1
        step = counts[patch]
        if not 0 <= patch < self.pp or not 1 <= step < self.steps:
            raise RuntimeError("Unexpected pipeline patch/step count")
        return self.cfg, boundary, step, patch

    @contextmanager
    def installed(self):
        g = self.group
        send, recv, get = g.pipeline_isend, g.recv_next, g.get_pipeline_recv_data

        def pipeline_isend(tensor, name="latent", segment_idx=-1):
            if name != "latent" or self.stage == self.pp - 1 or segment_idx < 0:
                return send(tensor, name=name, segment_idx=segment_idx)
            key = self.key(self.send_count, self.stage, int(segment_idx))
            c, b, t, p = key
            self.audit["eligible_send"] += 1
            if self.mode == "teacher":
                if key in self.tape:
                    raise RuntimeError("Duplicate teacher boundary")
                self.tape[key] = tensor.detach().to("cpu", copy=True)
            elif self.mode == "student":
                beta = float(self.gates[t, b, p, c])
                if beta != 1:
                    old = self.tape.get((c, b, t - 1, p))
                    if old is None or old.shape != tensor.shape or old.dtype != tensor.dtype:
                        raise RuntimeError("Missing or incompatible previous teacher boundary")
                    tensor = torch.lerp(tensor, old.to(tensor.device), 1 - beta)
                    self.audit["mixed_send"] += 1
            elif key in self.reuse:
                self.audit["virtual_send"] += 1
                self.audit["saved_bytes"] += tensor.numel() * tensor.element_size()
                return None
            self.audit["physical_send"] += 1
            return send(tensor, name=name, segment_idx=segment_idx)

        def recv_next():
            if not g.recv_tasks_queue:
                raise RuntimeError("No pipeline receive tasks")
            name, idx = g.recv_tasks_queue[0]
            if self.mode != "infer" or name != "latent" or self.stage == 0 or idx < 0:
                return recv()
            key = self.key(self.recv_count, self.stage - 1, int(idx))
            self.audit["eligible_recv"] += 1
            if key not in self.reuse:
                self.audit["physical_recv"] += 1
                return recv()
            g.recv_tasks_queue.pop(0)
            g.receiving_tasks.append((None, name, idx))
            self.audit["virtual_recv"] += 1

        def get_pipeline_recv_data(idx=-1, name="latent"):
            if self.mode != "infer" or name != "latent" or self.stage == 0 or idx < 0:
                return get(idx=idx, name=name)
            if not g.receiving_tasks:
                raise RuntimeError("Pipeline receive queue empty")
            work, queued_name, queued_idx = g.receiving_tasks[0]
            if (queued_name, queued_idx) != (name, idx):
                raise RuntimeError("Pipeline receive queue ordering mismatch")
            if work is None:
                g.receiving_tasks.pop(0)
                if idx not in self.cache:
                    raise RuntimeError("Pipeline reuse before initial fresh receive")
                # Keep the retained data independent of downstream in-place operations.
                return self.cache[idx].clone()
            tensor = get(idx=idx, name=name)
            self.cache[idx] = tensor.detach().clone()
            return tensor

        g.pipeline_isend, g.recv_next, g.get_pipeline_recv_data = pipeline_isend, recv_next, get_pipeline_recv_data
        try:
            yield self
            if g.recv_tasks_queue or g.receiving_tasks:
                raise RuntimeError("Undrained pipeline receive queues")
            expected = {p: self.steps - 1 for p in range(self.pp)}
            if self.stage < self.pp - 1 and dict(self.send_count) != expected:
                raise RuntimeError("Incomplete pipeline send schedule")
            if self.mode == "infer" and self.stage > 0 and dict(self.recv_count) != expected:
                raise RuntimeError("Incomplete pipeline receive schedule")
        finally:
            g.pipeline_isend, g.recv_next, g.get_pipeline_recv_data = send, recv, get
            self.cache.clear()


class PredictionTape:
    """Observe actual guided scheduler predictions; teacher forces student trajectory."""
    def __init__(self, scheduler, runtime, *, steps, pp, teacher=None):
        self.scheduler, self.runtime = scheduler, runtime
        self.steps, self.pp, self.teacher = steps, pp, teacher
        self.predictions = {}
        self.losses = []
        self.calls = defaultdict(int)

    @contextmanager
    def installed(self):
        original = self.scheduler.step

        def step(model_output, timestep, sample, *args, **kwargs):
            state = self.runtime()
            patch = int(state.pipeline_patch_idx) if state.patch_mode else -1
            # Sync step has patch -1; async counters start at step 1.
            t = self.calls[patch] + (1 if patch >= 0 else 0)
            self.calls[patch] += 1
            key = (t, patch)
            if not torch.isfinite(model_output).all():
                raise RuntimeError("Nonfinite guided prediction")
            if self.teacher is None:
                self.predictions[key] = (model_output.detach().to("cpu", copy=True),
                                         sample.detach().to("cpu", copy=True))
            else:
                target, teacher_sample = self.teacher[key]
                target = target.to(model_output.device)
                if target.shape != model_output.shape or target.dtype != model_output.dtype:
                    raise RuntimeError("Teacher/student prediction shape or dtype mismatch")
                if sample.shape != teacher_sample.shape or not torch.equal(sample, teacher_sample.to(sample.device)):
                    raise RuntimeError("Teacher-forced scheduler input diverged")
                self.losses.append((model_output.float() - target.float()).square().mean())
                # Keep original scheduler state and RNG use, driven by teacher.
                model_output = target
            return original(model_output, timestep, sample, *args, **kwargs)

        # xDiT scheduler wrappers forward ordinary __setattr__ to the
        # wrapped Diffusers scheduler. Override the wrapper itself, so the
        # actual xDiT scheduler call (including patch semantics) is observed.
        had_override = "step" in vars(self.scheduler)
        previous_override = vars(self.scheduler).get("step")
        object.__setattr__(self.scheduler, "step", step)
        try:
            yield self
        finally:
            if had_override:
                object.__setattr__(self.scheduler, "step", previous_override)
            else:
                object.__delattr__(self.scheduler, "step")

    def verify(self, last_stage):
        expected = {-1: 1, **{p: self.steps - 1 for p in range(self.pp)}}
        if dict(self.calls) != (expected if last_stage else {}):
            raise RuntimeError(f"Unexpected scheduler prediction coverage: got {dict(self.calls)}, expected {expected if last_stage else {}}")

    def loss(self):
        return torch.stack(self.losses).mean() if self.losses else None
