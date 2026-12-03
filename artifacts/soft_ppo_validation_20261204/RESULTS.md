# Soft PPO local validation results

## Protocol

Two seeds (1234, 5678), three arms (zero-action, soft-time, soft-full-path), one full 3,424-group cache pass per arm, FP32, batch 1. All ten MAPS evaluator conditions used the same frozen 123-pair development cohort, fixed inference seed 1234, native 1024x1024 RGB, and actual Fiji Rave pipeline. No official test images or formal training were used. The 123-pair development split was previously inspected; findings are exploratory.

Training on this zero-action baseline still updates Flow and critic; PPO is disabled. Each policy arm executes 6,848 optimizer passes across 3,424 groups. Peak CUDA allocation/reservation was captured by the process hook. Predictions and checkpoints remain on D: and are not included in this commit.

## Main metrics

| Condition | SSIM | PSNR | FID | Rave | Rc | Rp | tissue white | 32 px support MAE | 32 px amount MAE | H&E edge cosine |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| soft_full_path_s1234_policy_off | 0.0066 | 6.991 | 463.30 | 0.236 | 0.218 | 0.253 | 0.611 | 0.414 | 0.616 | 0.985 |
| soft_full_path_s1234_policy_on | 0.0067 | 7.084 | 463.12 | 0.247 | 0.222 | 0.272 | 0.628 | 0.403 | 0.581 | 0.985 |
| soft_full_path_s5678_policy_off | 0.0065 | 7.161 | 486.45 | 0.151 | 0.255 | 0.046 | 0.713 | 0.371 | 0.660 | 0.984 |
| soft_full_path_s5678_policy_on | 0.0065 | 7.227 | 484.27 | 0.185 | 0.258 | 0.113 | 0.729 | 0.360 | 0.622 | 0.983 |
| soft_time_s1234_policy_off | 0.0052 | 6.676 | 480.28 | 0.017 | 0.106 | -0.071 | 0.884 | 0.343 | 0.619 | 0.989 |
| soft_time_s1234_policy_on | 0.0058 | 7.153 | 481.00 | 0.134 | 0.148 | 0.120 | 0.962 | 0.322 | 0.448 | 0.990 |
| soft_time_s5678_policy_off | 0.0065 | 6.980 | 430.86 | 0.325 | 0.372 | 0.277 | 0.698 | 0.389 | 0.670 | 0.974 |
| soft_time_s5678_policy_on | 0.0075 | 7.511 | 451.25 | 0.332 | 0.393 | 0.271 | 0.830 | 0.334 | 0.476 | 0.969 |
| zero_action_s1234_policy_off | 0.0049 | 6.626 | 450.58 | 0.156 | 0.128 | 0.184 | 0.853 | 0.368 | 0.638 | 0.989 |
| zero_action_s5678_policy_off | 0.0065 | 7.180 | 537.44 | 0.235 | 0.191 | 0.279 | 0.773 | 0.400 | 0.604 | 0.985 |

## Frozen gate decisions

The thresholds in `screening_rules.md` apply separately to every seed and declared contrast. A contrast passes only if every metric passes.

| Seed | Contrast | ΔRave | ΔRc | ΔRp | ΔSSIM | ΔPSNR | ΔFID | Δwhite | Δedge | Gate |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1234 | soft_time training effect vs zero-action, policy off | -0.139 | -0.022 | -0.255 | +0.0003 | +0.050 | +29.70 | +0.031 | +0.0002 | FAIL |
| 1234 | soft_full_path training effect vs zero-action, policy off | +0.080 | +0.091 | +0.069 | +0.0017 | +0.364 | +12.72 | -0.242 | -0.0038 | FAIL |
| 1234 | soft_time inference policy on vs off | +0.117 | +0.042 | +0.191 | +0.0006 | +0.477 | +0.71 | +0.078 | +0.0005 | FAIL |
| 1234 | soft_full_path inference policy on vs off | +0.011 | +0.004 | +0.019 | +0.0001 | +0.093 | -0.18 | +0.017 | -0.0001 | FAIL |
| 1234 | Full-path vs soft-time credit, policy off | +0.218 | +0.112 | +0.324 | +0.0015 | +0.315 | -16.98 | -0.273 | -0.0041 | PASS |
| 1234 | Full-path vs soft-time credit, policy on | +0.113 | +0.074 | +0.152 | +0.0009 | -0.069 | -17.88 | -0.334 | -0.0046 | PASS |
| 5678 | soft_time training effect vs zero-action, policy off | +0.090 | +0.180 | -0.001 | -0.0000 | -0.200 | -106.58 | -0.075 | -0.0109 | FAIL |
| 5678 | soft_full_path training effect vs zero-action, policy off | -0.084 | +0.063 | -0.232 | -0.0000 | -0.019 | -50.99 | -0.060 | -0.0010 | FAIL |
| 5678 | soft_time inference policy on vs off | +0.008 | +0.022 | -0.006 | +0.0011 | +0.531 | +20.39 | +0.132 | -0.0048 | FAIL |
| 5678 | soft_full_path inference policy on vs off | +0.035 | +0.003 | +0.067 | +0.0001 | +0.066 | -2.18 | +0.017 | -0.0004 | FAIL |
| 5678 | Full-path vs soft-time credit, policy off | -0.174 | -0.117 | -0.231 | +0.0000 | +0.181 | +55.59 | +0.015 | +0.0098 | FAIL |
| 5678 | Full-path vs soft-time credit, policy on | -0.147 | -0.136 | -0.158 | -0.0010 | -0.285 | +33.02 | -0.100 | +0.0143 | FAIL |

**Gate outcome:** 2/12 contrasts pass; do not promote any arm that fails in either seed.

## Interpretation and limitations

- This is not a satisfactory image-quality result. In a visual spot check of four zero-action seed-1234 predictions, all showed severe horizontal banding; the example grid is local-only and not committed. The measured SSIM and PSNR are correspondingly very poor across conditions.
- Training-time sampled reward deltas are not independent evidence. Policy-on/off and training-effect comparisons are the relevant development-set checks; the frozen rule outcomes above decide promotion.
- FID produced finite values but every run emitted the SciPy singular-covariance warning on 123 pairs. Treat FID as unstable; do not infer a precise ranking from small differences.
- Fiji exited with code 1 for reference and generated batches, but in all 20 batches its `.done` marker, 123 unique measurement rows, expected dimensions, bit depth, and pixel area passed validation. Keep the exit anomaly in the record.
- Patient-level independence is not proven. Source-prefix disjointness is verified, but source prefixes are not patient IDs. The development set has 16 reserved prefixes and is previously inspected.
- The 32 px regional support/amount values and H&E edge cosine are diagnostics. No independent membrane annotation was scored; these do not establish cell-level HER2 localization.
- Full-path and soft-time are compared only on this exploratory development set. A passing engineering gate would still not authorize formal 50-epoch training or use of the official test set for tuning.

## Reproduction and integrity

Raw output images and weights remain in local run storage and are excluded; only sanitized logs, pseudonymized per-pair metrics, summary JSON, and provenance are committed. See `provenance.json`, `fiji_coverage_audit.json`, `prediction_integrity_audit.json`, and the archived JSONL training logs for exact hashes and counts.
