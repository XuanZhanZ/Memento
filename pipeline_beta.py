"""Learned PipeFusion boundary beta schema and safe whole-wave selection."""
from __future__ import annotations

import math

AXES = ["step", "boundary", "patch", "cfg"]
OBJECTIVE = "teacher-forced-pipefusion-guided-prediction-mse"
MODELS = ("sd3", "pixart", "sana")


def eligible_steps(steps, prefix=3, refresh=4, tail=1):
    if type(prefix) is not int or type(refresh) is not int or type(tail) is not int:
        raise ValueError("Schedule must use integer steps")
    if prefix < 2 or refresh < 1 or tail < 1 or prefix + tail >= steps:
        raise ValueError("Invalid protected pipeline schedule")
    return [t for t in range(prefix, steps - tail) if t % refresh]


def validate_export(export, model):
    if (model not in MODELS or export.get("model") != model
            or export.get("kind") != "pipeline_beta"
            or export.get("objective") != OBJECTIVE
            or export.get("axes") != AXES
            or export.get("training_complete") is not True
            or export.get("base_weights_frozen") is not True
            or export.get("training_mode") != "train"
            or export.get("not_proxy") is not True
            or type(export.get("completed_samples")) is not int
            or export["completed_samples"] < 1
            or export["completed_samples"] != export.get("requested_samples")
            or export.get("updates") != export["completed_samples"]
            or export.get("nonzero_data_gradient_verified") is not True):
        raise ValueError("Expected completed native pipeline beta learning")
    world = export.get("world")
    steps = export.get("steps")
    if world not in (4, 8) or steps not in (20, 28) or (model != "sd3" and steps != 20):
        raise ValueError("Unsupported pipeline topology or schedule")
    pp = world // 2
    shape = [steps, pp - 1, pp, 2]
    if export.get("shape") != shape or export.get("patches") != pp or export.get("warmup") != 1:
        raise ValueError("Pipeline beta shape, patches or warmup mismatch")
    if export.get("resolution") != [1024, 1024]:
        raise ValueError("Pipeline beta resolution mismatch")
    dtype = export.get("dtype")
    if dtype not in ("float16", "bfloat16") or (model != "sd3" and dtype != ("float16" if model == "pixart" else "bfloat16")):
        raise ValueError("Pipeline beta dtype mismatch")
    permitted = set(eligible_steps(steps, export["prefix"], export["refresh"], export["tail"]))

    def check(value, dims, coord=()):
        if dims:
            if not isinstance(value, list) or len(value) != dims[0]:
                raise ValueError("Malformed pipeline beta tensor")
            for i, x in enumerate(value):
                check(x, dims[1:], coord + (i,))
        elif (isinstance(value, bool) or not isinstance(value, (int, float))
              or not math.isfinite(value) or not 0 <= value <= 1
              or (coord[0] not in permitted and value != 1)):
            raise ValueError("Invalid or unprotected pipeline beta")

    check(export["beta"], shape)
    return shape, permitted


def derive_pipeline(export, model, *, pipe_steps=2, prefix=None, refresh=None, tail=None):
    shape, trained = validate_export(export, model)
    steps, boundaries, patches, _ = shape
    prefix = export["prefix"] if prefix is None else prefix
    refresh = export["refresh"] if refresh is None else refresh
    tail = export["tail"] if tail is None else tail
    allowed = set(eligible_steps(steps, prefix, refresh, tail)) & trained
    if type(pipe_steps) is not int or pipe_steps < 1:
        raise ValueError("pipe_steps must be positive")
    # Conservative wave priority: all branches, internal edges and patches
    # must tolerate reuse. Dynamic programming finds the minimum-cost exact
    # number of non-adjacent waves, rather than a greedy infeasible choice.
    costs = {t: max(x for b in export["beta"][t] for patch in b for x in patch)
             for t in allowed}
    dp = {(0, False): (0.0, ())}
    for t in range(steps):
        nxt = {}
        for (n, last), (score, selected) in dp.items():
            candidates = [(n, False, score, selected)]
            if t in allowed and not last and n < pipe_steps:
                candidates.append((n + 1, True, score + costs[t], selected + (t,)))
            for k, l, v, s in candidates:
                old = nxt.get((k, l))
                if old is None or (v, s) < old:
                    nxt[k, l] = (v, s)
        dp = nxt
    matches = [v for (n, _), v in dp.items() if n == pipe_steps]
    if not matches:
        raise ValueError("Requested non-adjacent pipeline reuse waves are infeasible")
    _, selected = min(matches)
    result = dict(model=model, kind="pipeline", source_kind="pipeline_beta",
                  source=OBJECTIVE, world=export["world"], steps=steps,
                  training_samples=export["completed_samples"], dtype=export["dtype"],
                  prefix=prefix, refresh=refresh, tail=tail, maximum_age=1,
                  warmup=1, patches=patches, resolution=[1024, 1024],
                  reuse_steps=list(selected),
                  reuse=[[c, b, t, p] for c in range(2) for b in range(boundaries)
                         for t in selected for p in range(patches)],
                  cache_type="internal latent PP boundary receiver-cache",
                  not_native_pp_boundary_beta=False)
    validate_pipeline_policy(result, model, export["world"], steps)
    return result


def validate_pipeline_policy(policy, model, world, steps):
    pp = world // 2
    if (policy.get("source_kind") != "pipeline_beta" or policy.get("source") != OBJECTIVE
            or policy.get("not_native_pp_boundary_beta") is not False
            or (policy.get("model"), policy.get("kind"), policy.get("world"), policy.get("steps"))
                != (model, "pipeline", world, steps)
            or policy.get("patches") != pp or policy.get("warmup") != 1
            or policy.get("resolution") != [1024, 1024]
            or policy.get("maximum_age") != 1):
        raise ValueError("Incompatible native pipeline beta policy")
    eligible = set(eligible_steps(steps, policy["prefix"], policy["refresh"], policy["tail"]))
    waves = policy["reuse_steps"]
    if (not isinstance(waves, list) or not waves or any(type(t) is not int for t in waves)
            or sorted(set(waves)) != waves
            or any(t not in eligible or t - 1 in waves for t in waves)):
        raise ValueError("Invalid pipeline wave schedule")
    expected = {(c, b, t, p) for c in range(2) for b in range(pp - 1)
                for t in waves for p in range(pp)}
    slots = policy["reuse"]
    if (not isinstance(slots, list) or any(not isinstance(s, list) or len(s) != 4 or any(type(x) is not int for x in s) for s in slots)
            or len(slots) != len(expected) or set(map(tuple, slots)) != expected):
        raise ValueError("Unmatched pipeline sender/receiver schedule")
    return expected
