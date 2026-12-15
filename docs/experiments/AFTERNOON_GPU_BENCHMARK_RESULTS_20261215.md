# GPU PPO and joint-update benchmark — 2026-12-15

## What was measured

The three PPO estimators were compared on the same RTX 5070 Ti, PyTorch 2.7.1+cu128 / CUDA 12.8, MIST-HER2 cache, seed 1234, batch 1, FP32, TF32 disabled, 4 data workers, and `retain_flow_activations=3`. Cache index SHA-256: `6819928e5488259264fbf99ac99169f1204aa1bbbcf81dd7e7c35387c763187e`.

Each arm completed 64 joint updates and wrote a checkpoint. These were short engineering profiles, not a full epoch or image-quality experiment. Wall times include process/model/data startup and final checkpoint writing.

| PPO estimator | 64 updates, end-to-end | Seconds/update | Peak allocated | Peak reserved | Throughput vs full exact |
|---|---:|---:|---:|---:|---:|
| Full-step exact counterfactual | 78.953 s | 1.2336 s | 11.056 GiB | 11.611 GiB | baseline |
| Uniform single-step exact | 71.718 s | 1.1206 s | 11.056 GiB | 11.611 GiB | +10.1% |
| Sensitivity approximation + 25% exact correction | 70.079 s | 1.0950 s | 11.056 GiB | 11.611 GiB | +12.7% |

The sensitivity method improved throughput by only 2.3% over uniform single-step exact in the full joint-update profile. Its isolated PPO collection median was 0.08948 s versus 0.10893 s for uniform exact and 0.20538 s for full exact, but collection is only part of the update and does not predict the end-to-end speedup.

On 50 synthetic PPO-collection iterations, the sensitivity estimator's mean absolute advantage error was 0.001586; mean absolute exact advantage was 0.030916, giving 5.13% relative error. This measures estimator agreement on synthetic inputs, not policy quality or unbiasedness on the training distribution.

## Stability and integrity checks

All three profiles completed 64 updates, accepted 128 PPO optimizer passes, had zero KL rollback passes and zero AMP overflows. Each saved profile checkpoint contained 1,016 tensors and zero non-finite floating-point values. Peak memory was effectively identical across arms. Isolated kernel timings and full raw logs are archived beside this report.

## Interpretation and limits

The two reduced-compute estimators shortened this 64-update profile; the sensitivity approximation added little end-to-end gain beyond uniform single-step exact. This supports a runtime choice only. The benchmark does not establish FID, SSIM, PSNR, Fiji Rave, staining style, texture, or downstream diagnostic improvement. The sensitivity error check used synthetic inputs, and the profiles were short, so neither long-run stability nor final model quality is established.

The benchmark's `phase_regional_od_state_detail` profiles are not an exact throughput comparison with the continuing formal run, whose objective is `phase_regional_od_expression`. Compare the three benchmark arms with each other; do not transfer their absolute seconds/update directly to the formal schedule.

## Formal training continuity

The concurrent formal MIST-HER2 run was paused only after preserving a verified full checkpoint at step 66,500 (SHA-256 `a730afa10d2f99377e6fe8f87269feed5a3fbc8ea7c5cfc1aafcf91d5932787f`). After the GPU profiles completed, it was resumed from that checkpoint with the same config hash, cache, seed, FP32/TF32 settings, worker count, batch size, and 50-epoch schedule. The resumed process was verified alive at PID 41484; the initial resume log had no stderr output. No benchmark checkpoint was used to resume formal training.

No model weights or prediction images are included in this Git branch. The benchmark checkpoints remain in the local `D:\2222\morphoflow_afternoon_benchmark_20261215` folder.
