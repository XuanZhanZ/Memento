# Learned β checkpoints

These compact JSON files contain learned coefficients, not diffusion model weights.
The four exports each cover 200 training samples and 20 denoising steps at
1024×1024. No training dataset, optimizer states, or model weights are included.

| Model | GPUs | Topology | Training samples | β shape | Artifact |
| --- | ---: | --- | ---: | --- | --- |
| SDXL base 1.0 | 4 | CFG2 × spatial2 | 200 | [20,70,2,2,2] | `sdxl/w4/` |
| SDXL base 1.0 | 8 | CFG2 × spatial4 | 200 | [20,70,2,4,4] | `sdxl/w8/` |
| SANA-1.5 | 4 | CFG2 × spatial2 | 200 | [20,20,2,2,2] | `sana/w4/` |
| SANA-1.5 | 8 | CFG2 × spatial4 | 200 | [20,20,2,4,4] | `sana/w8/` |

The SDXL four-GPU export was reconstructed from all four committed rank
checkpoints at the exact 200-sample boundary of a longer training run.
The SDXL eight-GPU export is from a completed 200-sample run. The SANA
exports are from completed 200-sample teacher/student MSE plus β-L2 runs;
completion metadata was normalized from the original PASS summaries without
changing any coefficients. Those summaries did not independently certify
nonzero data-loss gradients separately from the regularizer. The exports
and their accompanying summaries have been checked against the inference
policy readers. They are not a guarantee of benchmark performance.

## SDXL

```bash
torchrun --standalone --nproc-per-node=4 run.py infer \
  --model sdxl --model-dir /path/to/sdxl --data examples/prompts.jsonl \
  --world 4 --samples 1 --method memento --beta checkpoints/sdxl/w4 \
  --output runs/sdxl-smoke
```

## SANA

```bash
python policy.py --model sana --beta checkpoints/sana/w4/beta.json \
  --kind spatial --reuse 0.15 --output sana-spatial.json
torchrun --standalone --nproc-per-node=4 run.py infer \
  --model sana --model-dir /path/to/sana --data examples/prompts.jsonl \
  --world 4 --samples 1 --method memento --policy sana-spatial.json \
  --output runs/sana-smoke
```

For eight GPUs, select the matching `w8` artifact, use world size 8 and set
the process count to 8 on a single host. Derive a new SANA policy from the
eight-GPU β; do not reuse a four-GPU policy. For multi-host launch instructions,
see the repository README.
