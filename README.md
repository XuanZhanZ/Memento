# Memento — learned β training and multi-GPU inference

This research code provides a runnable entry point for learned communication
reuse on SDXL, Stable Video Diffusion (SVD), PixArt-α, SANA-1.5, and SD3 Medium.
The default is **200 training samples** (override with `--samples`). No model
weights, training data, proprietary server addresses, or experiment-result
images are included. Four learned β exports (SDXL/SANA, 4/8 GPUs,
200 training samples each) are available in [checkpoints/](checkpoints/README.md).

中文说明见 [README.zh-CN.md](README.zh-CN.md). Implementation provenance and
validation limits: [VALIDATION.md](VALIDATION.md).

## Supported paths

| Model | Resolution / denoising steps | Learned β | Native | Primary spatial baseline | Spatial Memento | OTIL adaptation | xDiT PipeFusion | PipeFusion × Memento |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SDXL base 1.0 | 1024² / 20 | ✓ | ✓ | DistriFusion | ✓ | ✓ | — | — |
| SVD img2vid | 1024×576 / 25; 14 frames | ✓ | ✓ | DistriFusion (SVD adaptation) | ✓ | ✓ | — | — |
| PixArt-α XL-2-1024-MS | 1024² / 20 | ✓ | ✓ | Sync spatial | ✓ | ✓ | ✓ | ✓ |
| SANA-1.5 1.6B | 1024² / 20 | ✓ | ✓ | Sync spatial | ✓ | ✓ | ✓ | ✓ |
| SD3 Medium 2B | 1024² / 20 (28 optional) | ✓ | ✓ | Sync spatial | ✓ | ✓ | ✓ | ✓ |

Spatial topology is CFG2 × spatial2/4 (4/8 GPUs); pipeline topology is CFG2 ×
PP2/4 with 2/4 pipeline patches. UNet models have no PipeFusion implementation
in this code. For SDXL and SVD, the primary spatial baseline is asynchronous
DistriFusion (`--method distrifusion`). SDXL uses a vendored upstream
implementation with transport adaptations; SVD uses a spatial-width adaptation
for video diffusion. For DiT models, the primary spatial baseline is
`--method sync`, which refreshes remote data at each exchange. UNet models
also expose `sync` for numerical diagnostics, not as a separate main benchmark.

## Setup

Linux, Python 3.10+, NVIDIA GPUs, CUDA-enabled PyTorch 2.6.0, NCCL, locally
available Diffusers model directories. Create **separate environments** for
UNet training, UNet inference, and DiT (the Diffusers APIs differ):

```bash
python -m venv .venv
source .venv/bin/activate
# Install PyTorch and matching torchvision for your CUDA runtime.
# Then install ONE of:
pip install -r requirements-train-unet.txt
# pip install -r requirements-infer-unet.txt
# pip install -r requirements-dit.txt
```

The vendored DistriFusion and xDiT sources are pinned snapshots; their original
licenses are retained. Do not install a conflicting xDiT revision. The top-level
entry point adds the pinned xDiT source directory to PYTHONPATH.

## Datasets

Use JSONL (or a JSON list). Each image sample is a prompt + seed; each SVD
sample is a condition image + seed.

```json
{"sample_id":"text-000000","prompt":"A forest in autumn","seed":233}
{"sample_id":"video-000000","image":"/path/to/condition.png","seed":233}
```

Use separate text and video manifests. The input list may contain more than
the requested count. The first `N` entries are used; insufficient entries fail
rather than repeating or truncating silently. For reproducibility, specify
sample IDs and seeds explicitly. Relative image paths are relative to the
manifest directory. Example files in `examples/` are illustrative, not the
original training dataset.

## Train

```bash
MODEL=sd3                # sdxl | svd | pixart | sana | sd3
MODEL_DIR=/path/to/diffusers-model
DATA=/path/to/manifest.jsonl
OUT=/path/to/runs/sd3-beta-w4
torchrun --standalone --nproc-per-node=4 run.py train \
  --model "$MODEL" --model-dir "$MODEL_DIR" --data "$DATA" \
  --world 4 --output "$OUT"
# Default --samples 200; replace 4 with 8 for independently learned W8 β.
```

For a quick smoke, add `--samples 1`. Add `--lambda-beta 0` to verify the
teacher/student data term produces gradients without a regularizer.
`--control` is an all-fresh numerical control without optimization; control
exports are rejected by learned-mask inference.

Outputs:
* SDXL/SVD: `$OUT/rank0/beta_pair.json`, `beta_pair.pt`, `summary.json`, per-rank logs/checkpoints.
* PixArt/SANA: `$OUT/training/run/beta.json` on rank0, checkpoint and summary for each rank.
* SD3: `$OUT/beta.json` on rank0, `$OUT/rank*/checkpoint.pt` and MSE/gradient logs.

The full directional β axes are [denoising step, layer, CFG branch, destination
spatial rank, source spatial rank]. First-step and local-diagonal coefficients
are exactly 1.

## Inference

Generate the same manifest with identical seeds on each method. Use a new
output directory each time. Native and the spatial baselines do not require learned β.

```bash
python run.py infer --model "$MODEL" --model-dir "$MODEL_DIR" \
  --data "$DATA" --world 1 --method native --output runs/native

# Use distrifusion for SDXL/SVD, or sync for PixArt/SANA/SD3.
case "$MODEL" in
  sdxl|svd) BASELINE=distrifusion ;;
  *) BASELINE=sync ;;
esac
torchrun --standalone --nproc-per-node=4 run.py infer \
  --model "$MODEL" --model-dir "$MODEL_DIR" --data "$DATA" --world 4 \
  --method "$BASELINE" --output runs/spatial-baseline
```

For SDXL or SVD, pass the completed trained artifact directly:

```bash
torchrun --standalone --nproc-per-node=4 run.py infer \
  --model sdxl --model-dir "$MODEL_DIR" --data "$DATA" --world 4 \
  --method memento --beta "$OUT/rank0" --threshold 0.60 --refresh 10 \
  --output runs/spatial-memento
```

For SD3, PixArt, or SANA, derive a deterministic shared mask first. This is a
conversion from soft learned β values to hard reuse decisions, not extra
training or selection using generated-image metrics.

```bash
# Set BETA to the rank0 beta.json from the matching W4/W8 run.
python policy.py --model "$MODEL" --beta "$BETA" --kind spatial \
  --reuse 0.15 --output spatial.json
torchrun --standalone --nproc-per-node=4 run.py infer \
  --model "$MODEL" --model-dir "$MODEL_DIR" --data "$DATA" --world 4 \
  --method memento --policy spatial.json --output runs/spatial-memento
```

The learned policy selects exactly the requested fraction of total layer-step
positions, protects the prefix/periodic/final steps and bounds cache age to
one. Some high fractions are infeasible and fail explicitly.

### OTIL spatial adaptations

The independent OTIL-style adapters do not require learned β or an external
policy. They preserve the model-specific communication representation: SDXL/SVD
use cosine-ranked spatial tiles and polling on attention K/V and convolution
halos; SD3 uses dynamic spatial-block polling using layer-0 K/V change; PixArt
and SANA use fixed rotating K/V token subsets. These are independent
adaptations, not the OTIL authors' implementation.

```bash
torchrun --standalone --nproc-per-node=4 run.py infer \
  --model "$MODEL" --model-dir "$MODEL_DIR" --data "$DATA" --world 4 \
  --method otil --fraction 0.85 --otil-prefix 3 --otil-refresh 4 \
  --output runs/otil
```

| Option | Meaning |
| --- | --- |
| `--fraction` | Fraction of eligible tiles/tokens refreshed on partial-update steps (default 0.85); 0.85 nominally reuses 15% of remote tiles/tokens on those steps. |
| `--otil-prefix` | Number of initial fully refreshed steps, including step 0 (minimum 1). |
| `--otil-refresh` | Extra full refresh when the zero-based step is a multiple of this interval; 0 disables periodic refresh. |
| `--otil-tile-size` | Tile side for SDXL/SVD feature grids or SD3 image-token grids. Not applicable to PixArt/SANA. |

Model-specific default schedules preserve the adapter designs:

| Model | Prefix | Periodic refresh | Tile side | Mandatory final full refresh |
| --- | ---: | ---: | ---: | --- |
| SDXL / SVD | 5 | 0 | 8 | Yes |
| SD3 | 5 | 0 | 4 | No |
| PixArt | 3 | 4 | — | Yes |
| SANA | 2 | 4 | — | No |

For SDXL/SVD, `--sync-warmup 0` is equivalent to `--otil-prefix 1`;
an explicit OTIL prefix takes precedence. SD3 tile size must divide its local
64×(64/spatial degree) image-token grid. Fraction is rounded to whole tiles or
tokens; prefix, periodic refresh, non-reused communication and index metadata
also contribute to total communication. A nominal update fraction is not the
end-to-end saved-byte fraction. Compare actual traffic and measured quality
with matched inputs and schedules.

### Native PipeFusion β training and Memento inference

The native pipeline trainer uses a different β table from spatial training:
`[denoising_step, internal_PP_boundary, patch, CFG_branch]`. The teacher is
unmodified xDiT PipeFusion, including its normal asynchronous attention
caches. The student uses the same teacher-forced scheduler trajectory and
sends a continuous mixture of the fresh student activation and the preceding
teacher activation at each eligible internal latent boundary.

```text
A_mix = sigmoid(logit) * A_current_student + (1 - sigmoid(logit)) * A_previous_teacher
L = mean((prediction_student - prediction_teacher)^2) + lambda * mean(beta^2)
```

The loss is measured on actual CFG-guided scheduler predictions at the last
pipeline stage. The base model is frozen. Since xDiT P2P operations do not
expose a differentiable cross-stage graph, two-sided simultaneous
perturbation (SPSA) in logit space estimates the data-loss gradient; Adam
updates only the logits and the regularizer gradient is analytic. Each
training sample runs one teacher and two perturbed student trajectories
(first sample also runs an all-fresh replay check). A nonzero data-loss
gradient is required for the export. This is not backpropagation through
NCCL, activation-distance calibration, or a spatial beta projection.

```bash
# SD3, PixArt, or SANA; default count 200, override with --samples.
torchrun --standalone --nproc-per-node=4 run.py train \
  --training-layout pipeline --model "$MODEL" --model-dir "$MODEL_DIR" \
  --data "$DATA" --world 4 --output runs/pf-beta-w4

# The exported native pipeline beta lives at the output root on rank 0.
python policy.py --model "$MODEL" --beta runs/pf-beta-w4/pipeline_beta.json \
  --kind pipeline --pipe-steps 2 --output pipeline.json

torchrun --standalone --nproc-per-node=4 run.py infer \
  --model "$MODEL" --model-dir "$MODEL_DIR" --data "$DATA" --world 4 \
  --method pipe_memento --policy pipeline.json --output runs/pf-memento

# Matching reference: ordinary, unmodified xDiT PipeFusion.
torchrun --standalone --nproc-per-node=4 run.py infer \
  --model "$MODEL" --model-dir "$MODEL_DIR" --data "$DATA" --world 4 \
  --method pipefusion --output runs/pf
```

The same commands support eight GPUs using a separately trained eight-GPU
export (change launcher rank count and `--world 8`). SD3 supports 20 or
28 steps; match training and inference dtype/schedule throughout. Training
options include `--pipeline-prefix` (3), `--pipeline-refresh` (4),
`--pipeline-tail` (1), `--pipeline-initial-beta` (0.9),
`--pipeline-lr` (0.01), `--pipeline-radius` (0.2), and
`--lambda-beta` (0.0001). Use `--samples 1 --lambda-beta 0` for a smoke
run, or `--control` for all-fresh replay only (no export). Data and seed
are reused in all three trajectories. The optimizer seed is fixed independently
of image noise seeds.

The hard policy selects the requested number of non-adjacent asynchronous
waves by minimizing the sum of each wave's maximum beta over all internal
boundaries, patches and CFG branches. The protected prefix, periodic and
final steps are fresh. Boundaries are only between adjacent stages:
no final-to-first scheduler feedback, text/context messages or synchronous
warmup messages are skipped. The receiver owns its previous fresh activation;
the matching sender omits transmission, and the receiver does not issue a
physical receive. All stages still compute; the optimization targets
communication, not stage-output compute skipping. Both endpoints and cache
coverage are checked on every sample.

An older compatibility path also accepts spatial beta exports and projects
them to pipeline waves. It is a separate approximate policy (stage-output
reuse on PixArt/SANA, internal latent receive-buffer reuse on SD3), not
native pipeline training. Its policy records
`not_native_pp_boundary_beta=true`. Evaluate the native pipeline version
against matched default PipeFusion outputs before claiming a speedup or
quality advantage. The included checkpoints are spatial β only; train
pipeline β with the commands above.

## Across hosts

On every host, use the same source code, model revision, data manifest and
learned checkpoint/policy. Each GPU rank is bound to one pre-assigned GPU.
For four hosts with one GPU each, run on each host (different NODE_RANK 0–3):

```bash
CUDA_VISIBLE_DEVICES=0 \
torchrun --nnodes=4 --nproc-per-node=1 --node-rank="$NODE_RANK" \
  --master-addr="$MASTER_ADDR" --master-port="$MASTER_PORT" run.py train \
  --model "$MODEL" --model-dir "$MODEL_DIR" --data "$DATA" \
  --world 4 --output "$OUT"
```

To use eight hosts, set both nnodes and world to 8. Specify the allocated
physical GPU index or UUID in CUDA_VISIBLE_DEVICES. For Ethernet select the
network interface using `NCCL_SOCKET_IFNAME` and `GLOO_SOCKET_IFNAME` on each
host (the actual interface name may differ by host). Set
`NCCL_SOCKET_FAMILY=AF_INET` for an IPv4-only interconnect.
`NCCL_IB_DISABLE` defaults to 1; override environment variables as appropriate. For forced no-P2P PCIe set
`NCCL_P2P_DISABLE=1` explicitly. The worker refuses unknown GPU telemetry or
foreign compute PIDs; it never terminates other jobs.

Use a shared filesystem or gather rank0 β/policy files explicitly before
distributed inference. Copies must exist at the matching local paths on each
host. The input count and rank-level outputs are checked.

## Validation

```bash
python -m unittest discover -s tests -v
python run.py --help
python policy.py --help
```

Add `--dry-run` to a run command to validate its full input count, selected
backend, and learned checkpoint or policy on CPU before reserving GPUs.
The code does not claim that every ported path has been re-run end-to-end
under the portable launcher; see [VALIDATION.md](VALIDATION.md).
