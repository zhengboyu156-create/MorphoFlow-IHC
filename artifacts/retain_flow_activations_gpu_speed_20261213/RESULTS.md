# Retained U-Net activation GPU speed check

Date: 2026-12-13 (Asia/Shanghai)

## Setup

- Baseline: `bbb1c9653410f3cdd9e4e3ef7c77e7087062c387`.
- Candidate: `perf/retain-flow-activations-20261213` at `5e6295bdda0e4cd0846d5e063593c35abf334e59`.
- MIST-HER2 training cache index SHA-256: `6819928e5488259264fbf99ac99169f1204aa1bbbcf81dd7e7c35387c763187e`; 4,642 training pairs. Both arms used the same cache, config, seed 1234, batch 1, FP32, MAPS schedule, and device.
- Config SHA-256: `635438cd2305ebb9fc68098b7e9800be7f0c066d3695ebf64ec7e24e9afa1248`.
- Python 3.12.4; PyTorch 2.7.1+cu128; CUDA 12.8; RTX 5070 Ti, 16 GB class.
- Each arm completed 11 updates: two warmups, eight timed updates, and one final diagnostic/save update. No formal training, test-image evaluation, FID, or Fiji Rave was run.

## Measured speed and memory

| Arm | Seconds per timed update | Peak allocated | Peak reserved |
| --- | ---: | ---: | ---: |
| Baseline, retention 0 | 1.1551 s | 3.58 GiB | 4.02 GiB |
| Candidate, retention 3 | 0.8740 s | 11.05 GiB | 11.61 GiB |

In this one A/B run, retention 3 was **1.3215× faster**, reducing timed update duration by **24.33%**. The candidate completed without OOM. A during-run `nvidia-smi` sample showed 14,151 MiB used of 16,303 MiB, leaving about 2,152 MiB at that instant; this is limited headroom for other GPU work.

Linear extrapolation using 232,100 updates for the 50-epoch schedule gives about **74.47 hours baseline vs 56.35 hours candidate**, or 18.12 hours saved, before checkpoint and diagnostic overhead. This is a rough projection from eight timed updates, not a full-run ETA. A repeated baseline measured 1.2064 s/update, 4.44% slower than the first baseline measurement, showing timing variability.

## Numerical comparison

The benchmark script completed both training arms and wrote its summary, then returned a nonzero status because exact equality checks failed:

- Logged update dictionaries were not bitwise equal.
- **762 of 1,016** checkpoint tensors differed between baseline and candidate; maximum absolute difference was `1.94971e-4`.
- Differences appeared in actual model and optimizer tensors, not only run metadata. All tensor shapes and dtypes matched, and the comparison found no non-finite tensors.

To check whether the strict mismatch was specific to the optimization, the baseline was repeated in a fresh process with the same seed and settings. That baseline-to-baseline comparison also differed in **762 of 1,016** tensors, with maximum absolute difference `2.12905e-4`; logged updates also differed. This is consistent with GPU-level numerical variation under this setup, but does not prove the optimized path is mathematically identical or establish that all A/B drift is unrelated to the code change. The exact-equivalence gate therefore remains **unpassed**.

The measured A/B loss differences at the final logged update were small (for example, flow loss 1.190612 vs 1.190598; PatchNCE 1.427237 vs 1.427288; adversarial loss 0.625105 vs 0.624705), but a short smoke run cannot establish equivalent long-run behavior or image quality.

## Decision

The RTX 5070 Ti run confirms a local speed gain for retention 3, with substantially higher VRAM use. It does **not** confirm bitwise equivalence. The same-baseline repeat shows that this script's strict bitwise comparison also fails without changing code, so the discrepancy needs to be interpreted as numerical drift rather than automatically as an optimization regression. No tolerance-based acceptance rule was defined here.

I do not recommend treating `--retain-flow-activations 3` as an unconditionally verified formal setting yet: it has little measured VRAM headroom and exact equivalence was not established. No model code or experiment config was changed in this verification. Raw logs, checkpoints, and temporary baseline code remain local; this branch contains only sanitized metrics and analysis.
