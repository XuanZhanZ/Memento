"""SD3-safe receiver-buffer reuse for xDiT PipeFusion.

Only the latent PP boundary is eligible.  Other named tensors retain xDiT's
original communication path and do not share counters or cache entries.
"""
from __future__ import annotations

from collections import defaultdict
import math

import torch


class MementoPipelineTransport:
    def __init__(self, group, *, mode, pp_rank, pp_world, cfg_rank, plan=None):
        assert mode in {"train", "infer", "control"}
        self.group = group
        self.mode = mode
        self.pp_rank = pp_rank
        self.pp_world = pp_world
        self.cfg_rank = cfg_rank
        self.plan = plan or {"reuse": []}
        self.reuse = {tuple(x) for x in self.plan.get("reuse", [])}
        self.send_counts = defaultdict(int)
        self.recv_counts = defaultdict(int)
        self.previous = {}
        self.pending_stats = []
        self.records = []
        self.audit = defaultdict(int)
        self._orig_isend = group.pipeline_isend
        self._orig_recv_next = group.recv_next
        self._orig_get_recv = group.get_pipeline_recv_data

    @staticmethod
    def _step(counter, patch):
        step = counter[patch] + 1
        counter[patch] += 1
        return step

    def _key(self, boundary, step, patch):
        return (self.cfg_rank, boundary, step, patch)

    def install(self):
        manager = self

        def pipeline_isend(tensor, name="latent", segment_idx=-1):
            # Preserve every non-latent message and every ring/sync edge.
            if name != "latent" or manager.pp_rank == manager.pp_world - 1 or segment_idx < 0:
                manager.audit["delegated_send"] += 1
                return manager._orig_isend(tensor, name=name, segment_idx=segment_idx)
            patch = int(segment_idx)
            step = manager._step(manager.send_counts, patch)
            key = manager._key(manager.pp_rank, step, patch)
            manager.audit["eligible_send"] += 1
            manager.audit["logical_bytes"] += tensor.numel() * tensor.element_size()
            if manager.mode == "train":
                old = manager.previous.get(patch)
                if old is not None:
                    x = tensor.detach().float()
                    y = old.float()
                    diff = x - y
                    rel_l2 = torch.linalg.vector_norm(diff) / torch.linalg.vector_norm(x).clamp_min(1e-12)
                    cosine = torch.nn.functional.cosine_similarity(x.reshape(1, -1), y.reshape(1, -1)).squeeze(0)
                    manager.pending_stats.append((key, rel_l2, cosine))
                manager.previous[patch] = tensor.detach().clone()
            if manager.mode == "infer" and key in manager.reuse:
                manager.audit["virtual_send"] += 1
                manager.audit["saved_bytes"] += tensor.numel() * tensor.element_size()
                return None
            manager.audit["physical_send"] += 1
            return manager._orig_isend(tensor, name=name, segment_idx=segment_idx)

        def recv_next():
            if not manager.group.recv_tasks_queue:
                raise ValueError("No more tasks to receive")
            name, idx = manager.group.recv_tasks_queue.pop(0)
            # Non-latent, rank-zero, and sync traffic stays exact.
            if name != "latent" or manager.pp_rank == 0 or idx < 0:
                manager.group._check_shape_and_buffer(recv_prev=True, name=name, segment_idx=idx)
                manager.group.receiving_tasks.append(
                    (manager.group._pipeline_irecv(manager.group.recv_buffer[name][idx]), name, idx)
                )
                manager.audit["delegated_recv"] += 1
                return
            patch = int(idx)
            step = manager._step(manager.recv_counts, patch)
            key = manager._key(manager.pp_rank - 1, step, patch)
            manager.audit["eligible_recv"] += 1
            if manager.mode == "infer" and key in manager.reuse:
                manager.group.receiving_tasks.append((None, name, idx))
                manager.audit["virtual_recv"] += 1
                return
            manager.group._check_shape_and_buffer(recv_prev=True, name=name, segment_idx=idx)
            manager.group.receiving_tasks.append(
                (manager.group._pipeline_irecv(manager.group.recv_buffer[name][idx]), name, idx)
            )
            manager.audit["physical_recv"] += 1

        def get_pipeline_recv_data(idx=-1, name="latent"):
            assert manager.group.receiving_tasks
            work, queued_name, queued_idx = manager.group.receiving_tasks.pop(0)
            assert queued_name == name and queued_idx == idx
            if work is not None:
                work.wait()
            return manager.group.recv_buffer[name][idx]

        self.group.pipeline_isend = pipeline_isend
        self.group.recv_next = recv_next
        self.group.get_pipeline_recv_data = get_pipeline_recv_data
        return self

    def finalize(self):
        if self.pending_stats:
            keys = [x[0] for x in self.pending_stats]
            rel = torch.stack([x[1] for x in self.pending_stats]).detach().cpu().tolist()
            cos = torch.stack([x[2] for x in self.pending_stats]).detach().cpu().tolist()
            self.records = [
                {"key": list(k), "rel_l2": float(r), "cosine": float(c)}
                for k, r, c in zip(keys, rel, cos)
                if math.isfinite(r) and math.isfinite(c)
            ]
        assert not self.group.recv_tasks_queue and not self.group.receiving_tasks
        return {"records": self.records, "audit": dict(self.audit)}


def build_plan(all_rank_payloads, *, steps=20, patches=2, refresh_interval=5, reuse_quantile=0.5):
    by_slot = defaultdict(list)
    for payload in all_rank_payloads:
        for row in payload.get("transport", {}).get("records", []):
            cfg, boundary, step, patch = row["key"]
            by_slot[(boundary, step, patch)].append(float(row["rel_l2"]))
    coupled = {slot: max(values) for slot, values in by_slot.items() if len(values) == 2}
    candidates = sorted(
        score for (boundary, step, patch), score in coupled.items()
        if step not in (1, steps - 1) and step % refresh_interval != 0
    )
    threshold = candidates[min(len(candidates) - 1, int(len(candidates) * reuse_quantile))] if candidates else -1.0
    reuse = []
    for (boundary, step, patch), score in sorted(coupled.items()):
        if step in (1, steps - 1) or step % refresh_interval == 0 or score > threshold:
            continue
        for cfg in (0, 1):
            reuse.append([cfg, boundary, step, patch])
    return {
        "version": 2,
        "policy": "cfg_coupled_latent_only_rel_l2_quantile",
        "steps": steps,
        "patches": patches,
        "refresh_interval": refresh_interval,
        "reuse_quantile": reuse_quantile,
        "threshold": threshold,
        "coupled_slots": len(coupled),
        "reuse": reuse,
    }
