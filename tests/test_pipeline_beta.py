import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pipeline_beta import AXES, OBJECTIVE, derive_pipeline, eligible_steps, validate_export, validate_pipeline_policy

try:
    import torch
except ImportError:
    torch = None


def fixture(model, world, steps=20):
    p = world // 2
    eligible = eligible_steps(steps)
    beta = [[[[.5 + t / 100 if t in eligible else 1. for c in range(2)]
              for patch in range(p)] for b in range(p - 1)] for t in range(steps)]
    return dict(model=model, kind="pipeline_beta", axes=AXES, objective=OBJECTIVE,
                training_complete=True, training_mode="train", base_weights_frozen=True,
                not_proxy=True, completed_samples=7, requested_samples=7, updates=7,
                nonzero_data_gradient_verified=True, world=world, steps=steps,
                shape=[steps, p - 1, p, 2], patches=p, warmup=1, resolution=[1024, 1024],
                prefix=3, tail=1, refresh=4,
                dtype="float16" if model == "pixart" else "bfloat16", beta=beta)


class PipelinePolicyTests(unittest.TestCase):
    def test_native_pipeline_policy_and_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            (base / "model").mkdir()
            (base / "model/model_index.json").write_text("{}")
            data = base / "data.jsonl"
            data.write_text("\n".join(json.dumps(dict(prompt="test", seed=i, sample_id=f"p{i}")) for i in range(200)))
            for model in ("sd3", "sana", "pixart"):
                for world in (4, 8):
                    steps = 28 if model == "sd3" and world == 8 else 20
                    common = ["--model", model, "--model-dir", str(base / "model"),
                              "--data", str(data), "--output", str(base / "out"),
                              "--world", str(world), "--steps", str(steps), "--dry-run"]

                    def run(task, *extra):
                        return json.loads(subprocess.check_output(
                            [sys.executable, str(ROOT / "run.py"), task, *common, *extra], text=True))

                    training = run("train", "--training-layout", "pipeline")
                    self.assertEqual(training["validated_samples"], 200)
                    self.assertEqual(Path(training["command"][2]).name, "pipeline_runner.py")
                    export = fixture(model, world, steps)
                    b, p = base / "beta.json", base / f"{model}-{world}.json"
                    b.write_text(json.dumps(export))
                    subprocess.check_call([sys.executable, str(ROOT / "policy.py"),
                                           "--kind", "pipeline", "--model", model,
                                           "--beta", str(b), "--pipe-steps", "2", "--output", str(p)])
                    policy = json.loads(p.read_text())
                    self.assertEqual(policy["source_kind"], "pipeline_beta")
                    self.assertEqual(len(policy["reuse"]), 2 * 2 * (world // 2 - 1) * (world // 2))
                    self.assertEqual(policy["training_samples"], 7)
                    command = run("infer", "--method", "pipe_memento", "--policy", str(p))
                    self.assertEqual(Path(command["command"][2]).name, "pipeline_runner.py")

    def test_reject_bad_export_and_unmatched_plan(self):
        export = fixture("sana", 8)
        export["beta"][0][0][0][0] = .5
        with self.assertRaises(ValueError):
            validate_export(export, "sana")
        export = fixture("sana", 8)
        export["nonzero_data_gradient_verified"] = False
        with self.assertRaises(ValueError):
            derive_pipeline(export, "sana")
        export = fixture("sana", 8)
        with self.assertRaises(ValueError):
            derive_pipeline(export, "sana", pipe_steps=20)
        policy = derive_pipeline(export, "sana")
        policy["reuse"].pop()
        with self.assertRaises(ValueError):
            validate_pipeline_policy(policy, "sana", 8, 20)


@unittest.skipIf(torch is None, "Optional CPU PyTorch dependency not installed")
class PipelineTensorTests(unittest.TestCase):
    def test_spsa_data_updates_only_eligible_beta(self):
        from pipeline_runner import estimated_gradient, make_gates, perturb
        logits = torch.tensor([0., 0.], requires_grad=True)
        mask = torch.tensor([False, True])
        before = make_gates(logits, mask).detach()
        radius = .2
        plus, minus, direction = perturb(logits.detach(), mask, radius, torch.Generator().manual_seed(1))
        # Tiny deterministic differentiable teacher/student prediction oracle.
        def objective(g):
            return float((g[1] * 2 + (1 - g[1]) * .4 - 2).square())

        gradient, slope = estimated_gradient(objective(plus), objective(minus), radius,
                                             direction, logits.detach(), mask, 0.)
        self.assertNotEqual(slope, 0)
        optimizer = torch.optim.Adam([logits], lr=.01)
        logits.grad = gradient
        optimizer.step()
        after = make_gates(logits, mask).detach()
        self.assertEqual(float(after[0]), 1)
        self.assertGreater(float(after[1]), float(before[1]))

    def test_teacher_sender_and_soft_student(self):
        from pipeline_boundary import PipelineBoundary

        class Group:
            def __init__(self):
                self.sent = []
                self.recv_tasks_queue, self.receiving_tasks = [], []

            def pipeline_isend(self, tensor, **kwargs):
                self.sent.append((tensor.clone(), kwargs))

            def recv_next(self):
                raise AssertionError("Sender only")

            def get_pipeline_recv_data(self, **kwargs):
                raise AssertionError("Sender only")

        tape, group = {}, Group()
        teacher = PipelineBoundary(group, cfg=0, stage=0, pp=2, steps=4, mode="teacher", tape=tape)
        with teacher.installed():
            for t in (1, 2, 3):
                for patch in (0, 1):
                    group.pipeline_isend(torch.tensor([float(t)]), segment_idx=patch)
        self.assertEqual(len(tape), 6)
        group.sent.clear()
        gates = torch.ones((4, 1, 2, 2))
        gates[2, 0, :, 0] = .25
        student = PipelineBoundary(group, cfg=0, stage=0, pp=2, steps=4, mode="student", tape=tape, gates=gates)
        with student.installed():
            for t in (1, 2, 3):
                for patch in (0, 1):
                    group.pipeline_isend(torch.tensor([float(t)]), segment_idx=patch)
        self.assertEqual(float(group.sent[2][0]), 1.25)
        self.assertEqual(student.audit["mixed_send"], 2)
        group.sent.clear()
        infer = PipelineBoundary(group, cfg=0, stage=0, pp=2, steps=4, mode="infer",
                                 reuse=[(0, 0, 2, p) for p in (0, 1)])
        with infer.installed():
            for t in (1, 2, 3):
                for patch in (0, 1):
                    group.pipeline_isend(torch.tensor([float(t)]), segment_idx=patch)
        self.assertEqual(len(group.sent), 4)
        self.assertEqual(infer.audit["virtual_send"], 2)

    def test_receiver_owned_cache_and_context_queue(self):
        from pipeline_boundary import PipelineBoundary

        class Group:
            def __init__(self):
                self.recv_tasks_queue, self.receiving_tasks = [], []
                self.value = None
                self.physical = 0

            def pipeline_isend(self, *args, **kwargs):
                pass

            def recv_next(self):
                name, idx = self.recv_tasks_queue.pop(0)
                self.receiving_tasks.append((self.value, name, idx))
                self.physical += 1

            def get_pipeline_recv_data(self, idx=-1, name="latent"):
                t, n, p = self.receiving_tasks.pop(0)
                assert (n, p) == (name, idx)
                return t

        g = Group()
        manager = PipelineBoundary(g, cfg=1, stage=1, pp=2, steps=4, mode="infer",
                                   reuse=[(1, 0, 2, p) for p in (0, 1)])
        with manager.installed():
            for t in (1, 2, 3):
                g.recv_tasks_queue.append(("encoder_hidden_states", 0))
                g.value = torch.tensor([100. + t])
                g.recv_next()
                self.assertEqual(float(g.get_pipeline_recv_data(0, "encoder_hidden_states")), 100. + t)
                for p in (0, 1):
                    g.value = torch.tensor([float(t)])
                    g.recv_tasks_queue.append(("latent", p))
                    g.recv_next()
                    x = g.get_pipeline_recv_data(p)
                    self.assertEqual(float(x), 1. if t == 2 else float(t))
                    x.fill_(-99.)  # mutating returned tensors must not damage cache
        self.assertEqual(manager.audit["virtual_recv"], 2)
        self.assertEqual(g.physical, 7)

    def test_guided_prediction_mse_teacher_forcing(self):
        from pipeline_boundary import PredictionTape

        class Scheduler:
            def step(self, model_output, timestep, sample):
                return sample - model_output

        class ForwardingWrapper:
            def __init__(self):
                object.__setattr__(self, "module", Scheduler())

            def __setattr__(self, name, value):
                # Match xDiT's wrapper attribute delegation.
                setattr(self.module, name, value)

            def step(self, *args):
                return self.module.step(*args)

        scheduler = ForwardingWrapper()
        state = SimpleNamespace(patch_mode=False, pipeline_patch_idx=0)
        teacher = PredictionTape(scheduler, lambda: state, steps=3, pp=2)

        def evaluate(offset=0):
            state.patch_mode = False
            for t in range(3):
                state.patch_mode = t > 0
                for p in range(2 if state.patch_mode else 1):
                    state.pipeline_patch_idx = p
                    self.assertEqual(float(scheduler.step(torch.tensor([2. + offset]), t, torch.tensor([7.]))), 5.)

        with teacher.installed():
            evaluate()
        teacher.verify(True)
        student = PredictionTape(scheduler, lambda: state, steps=3, pp=2, teacher=teacher.predictions)
        with student.installed():
            evaluate(offset=1)
        student.verify(True)
        self.assertEqual(float(student.loss()), 1.)


if __name__ == "__main__":
    unittest.main()
