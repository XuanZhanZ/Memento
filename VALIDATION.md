# Validation and provenance

## Implementations

| Model | Training | Inference |
| --- | --- | --- |
| SDXL | CFG2 spatial directional teacher/student MSE | Upstream DistriFusion with directional transport adaptations |
| SVD | CFG2 spatial-width directional teacher/student MSE | DistriFusion-style spatial-width transport preserving temporal operations |
| PixArt | Gradient-scaled learned directional β | Learned β and slab-based layer reuse |
| SANA | Learned directional β for linear attention sufficient statistics | Spatial and pipeline inference |
| SD3 | Differentiable directional teacher/student MSE, FP32 context mean, BF16 and checkpoint recomputation | Synchronized joint attention, learned masks and PP latent boundary cache |

## Validation level

* CPU tests cover input counts, CFG layouts, model-specific command plans,
  spatial baseline selection, learned masks and checkpoint validation.
* OTIL launcher configuration is covered for all five models at both 4/8
  ranks. CPU transport tests cover UNet tile polling and SD3 partial updates,
  cache initialization and refresh. The unified OTIL paths have not been
  newly verified end-to-end on GPUs.
* A 4×RTX 4090 SD3 Medium training smoke used 1024², 20 denoising steps,
  one input/seed, BF16 and `--lambda-beta 0`. All ranks completed the 19
  eligible optimization steps with nonzero data-loss gradient updates and
  frozen base weights. The exported β shape was [20, 24, 2, 2, 2].
* The renamed unified inference launcher was exercised on four RTX 4090
  GPUs with SD3 Medium at 1024², 20 denoising steps, one matched input and
  seed, using the separately trained one-sample smoke β. Both spatial
  Memento (15% layer-step budget, 5.7964 s) and PipeFusion × Memento
  (two selected waves, 1.3908 s) completed successfully. These times are
  functional smoke measurements, not comparative benchmarks. The first
  spatial attempt failed during NCCL initialization because an unreachable
  IPv6 interface was automatically selected; explicitly selecting the
  reachable Ethernet interface and IPv4 corrected the launch. The
  smoke β is not distributed with the repository.
* The bundled SDXL and SANA 4/8-GPU, 200-sample β exports passed CPU
  checkpoint validation and inference command checks.
* The backend implementations have been exercised in experiments, but not
  every combination has been run through the unified launcher. A full
  200-sample run and an 8-GPU SD3 teacher/student training run are not
  verified under this launcher. Run a one-sample control and smoke test
  before a large run, especially on a new environment. Results from a
  trajectory-proxy policy do not validate the learned MSE policy.
* Native PipeFusion beta training is implemented in `pipeline_runner.py`.
  It optimizes actual teacher-forced guided prediction MSE with a two-sided
  SPSA logit-gradient estimator and Adam, not cross-stage autograd.
  CPU tests cover all three DiT launch plans, nonzero data-loss gradient
  updates, protected slots, teacher forcing, sender/receiver matching,
  receiver cache ownership and strict policy validation.
* Native PipeFusion training and hard inference passed a real four-GPU
  SD3 Medium functional test (RTX 4090, CFG2 × PP2, two patches, BF16,
  1024², 20 steps, one sample). The first attempt exposed xDiT's scheduler
  attribute forwarding behavior; the corrected hook overrides the wrapper
  itself. With zero beta regularization, the all-fresh replay prediction
  MSE was exactly 0, the data-loss directional derivative estimate was
  nonzero (0.0001228496), and one optimizer update completed in 6.0596 s
  including the fresh control. The native learned export produced a two-wave
  hard policy; inference passed on all four ranks in 1.3921 s, generated a
  valid 1024×1024 RGB PNG, and omitted 8 matched sends/receives, saving
  50,331,648 logical latent payload bytes in total. These are functional
  smoke results, not speed/quality comparisons. The native pipeline
  backends for the other DiT models and eight-GPU configurations have CPU
  validation only; run per-model one-sample controls before full training.
  The one-sample export is not bundled.
* The older spatial-to-wave projection remains a separate approximate
  inference policy; it does not establish native PP-boundary training.
  For both paths evaluate with matched inputs and seeds against base
  PipeFusion.

## OTIL adaptations

SDXL and SVD use independently implemented cosine-ranked spatial tile polling.
SD3 uses layer-0 change scores and token-index exchange; PixArt and SANA use
fixed rotating token subsets. These adapters are not official OTIL source
code and do not require learned β.

## Third-party provenance

- DistriFusion: mit-han-lab/distrifuser commit
  8aebdd6d0db87884ba03dc596c98d28f3f38a1a3. See
  `third_party/LICENSE.distrifusion.txt`. Vendored files are verified and
  runtime-copy patched to use the isolated visible device (cuda:0).
- xDiT: xdit-project/xDiT commit fb8fb0e437a8745b9629020759de31d1626a4a7b,
  version 0.4.4, Apache 2.0. Original license is in
  `third_party/xdit/LICENSE.txt`.
- Model checkpoints and datasets have their own terms and must be acquired
  separately. This repository grants no license for those external assets.
