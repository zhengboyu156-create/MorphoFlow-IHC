# Joint-flow GPU speed comparison (2026-12-14)

## Scope and method

Compared the pre-second-pass implementation at `5e6295b` with candidate code at `5ac847d` on an RTX 5070 Ti using PyTorch 2.7.1 / CUDA 12.8, the same official MIST-HER2 cache (4,642 train pairs), seed 1234, FP32, batch 1, the same palette-plus-spatial-DAB config, and a matched activation-retention count in all three arms. Each arm used two warmup updates, 16 timed updates, then one diagnostic/final update. Each workers setting included a baseline, candidate, and repeated baseline A/A control.

The test ran no official test images and did not start full training. It compares implementation throughput and short-run numerical behavior only.

## Throughput

| Retained U-Net calls | Data workers | Baseline s/update | Candidate s/update | Speedup | Candidate peak reserved |
|---:|---:|---:|---:|---:|---:|
| 2 | 0 | 0.9001 | 0.8942 | 1.0065× (0.65%) | 9.08 GiB |
| 2 | 4 | 0.8693 | 0.8612 | 1.0094× (0.94%) | 9.08 GiB |
| 3 | 0 | 0.8510 | 0.8449 | 1.0072× (0.72%) | 11.62 GiB |
| 3 | 4 | 0.8427 | 0.8358 | 1.0083× (0.83%) | 11.62 GiB |

Four workers were faster in all four observed candidate comparisons: about 1.1% at retention 3 and 3.8% at retention 2. Retention 2 leaves about 2.5 GiB more CUDA reserved-memory headroom and is the safer setting on this 16 GB card. Worker-count benefits are measured over 16 updates and should be treated as short-run estimates.

The second-pass code changes, isolated from activation retention by matching that setting in all arms, improved GPU throughput by only about 0.6–0.9%. The earlier approximately 21% comparison was confounded: it compared baseline retention 0 with candidate retention 3 and must not be attributed to the second pass.

## Numerical comparison

The three-run A/A controls themselves were not bitwise identical on CUDA: in each setting, 762 of 1,016 checkpoint tensors differed. The candidate A/B runs also differed in 762 tensors. Maximum absolute checkpoint differences were:

| Retention/workers | A/B max abs | A/A max abs | Logged-field differences A/B vs A/A |
|---|---:|---:|---:|
| 2 / 0 | 0.000222 | 0.000275 | 33 vs 28 |
| 2 / 4 | 0.000362 | 0.000278 | 32 vs 28 |
| 3 / 0 | 0.000476 | 0.000278 | 31 vs 29 |
| 3 / 4 | 0.000182 | 0.000303 | 31 vs 29 |

The first logged update matched exactly for retention 3/workers 0; other first-update comparisons had zero to two changed scalar fields. Most differences appeared by the final diagnostic update. This is consistent with small CUDA numerical drift accumulating, but the A/B run exceeded the single-repeat A/A control in some settings. Therefore this benchmark does **not** establish bitwise equivalence or full-run image-quality equivalence.

The benchmark harness now records repeated-baseline drift and uses the same activation-retention setting for baseline, candidate, and A/A arms. Full regression: **154 passed**; `compileall` and `git diff --check` passed.

## Recommendation

Use `--workers 4 --retain-flow-activations 2` if prioritizing GPU headroom and throughput. The worker setting improved all observed runs; the code-level second-pass gain was under 1%, so retaining the prior implementation is a reasonable choice when minimizing numerical changes matters more than saving a few minutes over a long run. No FID, SSIM, PSNR, Rave, or visual-quality comparison was performed.

Raw `summary.json` and JSON training logs for all four settings are under [`artifacts/joint_flow_gpu_speed_second_pass_20261214`](../../artifacts/joint_flow_gpu_speed_second_pass_20261214). Checkpoints were not uploaded.
