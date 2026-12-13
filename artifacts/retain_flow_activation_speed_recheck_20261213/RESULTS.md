# Retained-flow activation speed and numerical-drift recheck

Date: 2026-12-13 (Asia/Shanghai)

## Tested code and protocol

- Training optimization: `perf/retain-flow-activations-20261213` at `5e6295bdda0e4cd0846d5e063593c35abf334e59`.
- Benchmark harness with A/A control: `743307bec6b3da2ddcab92e51b7422f00c2adecc`.
- Current branch head also documents the measured 16 GB recommendation at `02d9284debbe2baa98a104fcc962fd573c97d2f7`.
- Device: RTX 5070 Ti; Python 3.12.4; PyTorch 2.7.1+cu128; CUDA 12.8.
- Both A/B runs used the same MIST-HER2 cache (4,642 training pairs), config, seed 1234, batch 1, FP32, and MAPS schedule. Cache index SHA-256: `6819928e5488259264fbf99ac99169f1204aa1bbbcf81dd7e7c35387c763187e`. Config SHA-256: `635438cd2305ebb9fc68098b7e9800be7f0c066d3695ebf64ec7e24e9afa1248`.
- Each arm ran 11 updates: 2 warmups, 8 timed, 1 diagnostic/save. A same-baseline repeat was included in each comparison. No official test images were used.

## Measured speed and memory

| Retained activations | Baseline s/update | Candidate s/update | Speedup | Time saved | Candidate peak allocated / reserved |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 1.1675 | 0.9302 | 1.255× | 20.32% | 8.56 / 9.07 GiB |
| 3 | 1.1697 | 0.8824 | 1.326× | 24.56% | 11.05 / 11.61 GiB |

Retention 3 is about 5.4% faster than retention 2, at an additional 2.54 GiB peak reserved memory. Both completed without OOM. On this 16 GB card, retention 2 is the better starting setting. Retention 3 remains an option when more memory headroom is available.

Linear extrapolation to the 50-epoch schedule (232,100 updates) is roughly 75.27 h baseline to 59.97 h at retention 2, or 75.41 h to 56.89 h at retention 3. These estimates exclude save/diagnostic overhead and derive from eight timed updates per arm; they are not full-run measurements. Moving from 2 to 3 would save about 3.23 additional hours by this rough projection.

## A/B and A/A numerical checks

The updated benchmark now runs a same-baseline repeat and reports bitwise comparisons separately. Both A/B comparisons had finite checkpoint tensors, matching shapes/dtypes, matching cache/config metadata, and completed training records. The harness returned success with `completed_with_numeric_drift`; it did not turn numerical drift into an equivalence pass.

- Retention 2: A/B differed in 762/1,016 state tensors, max absolute difference `1.61387e-4`. The baseline repeat differed in 762/1,016, max `1.64551e-4`.
- Retention 3: A/B differed in 762/1,016 state tensors, max absolute difference `1.24361e-4`. The baseline repeat differed in 759/1,016, max `1.60742e-4`.
- Logged training fields also differed in both A/B and A/A controls. At the final logged update, the number of changed fields was similar for A/B and A/A in both runs.

The A/B drift is within the same observed scale as a fresh-process repeat of the unchanged baseline. That supports GPU numerical variation as a plausible source, but does not prove mathematical identity or long-run equivalence. No tolerance-based equivalence threshold was set.

## Changes and decision

The training model, loss formulas, PPO mechanism, precision, and experiment config were not changed by this follow-up. The benchmark now runs an A/A baseline control, verifies finite logged statistics, reports bitwise drift without treating every GPU difference as a failed run, and still fails on incomplete runs, safety events, non-finite values, mismatched settings/cache, or dirty candidate code.

The benchmark default and runbook recommendation are now retention 2 for a 16 GB RTX 5070 Ti. The training CLI itself remains opt-in with default 0; a future formal command must explicitly choose the retention count.

Full regression tests, FID, Fiji Rave, and formal training were not run in this follow-up. The measured speed gain is not evidence of improved image quality. Raw logs, checkpoints, images, and private paths remain local.
