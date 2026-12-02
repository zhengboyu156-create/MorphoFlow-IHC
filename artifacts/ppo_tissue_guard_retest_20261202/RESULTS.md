# PPO tissue-white guard retest (2026-12-02)

## Outcome

The relative tissue-white guard reduced the policy-induced white-clipping increase on both seeds in the matched 123-pair development evaluation. The guarded same-checkpoint policy-on/off differences were **+0.85 pp** (seed 1234) and **+0.71 pp** (seed 5678), both within the frozen +1.00 pp limit. Matched no-guard continuation controls rose by **+10.92 pp** and **+14.13 pp**. Comparing policy-on outputs across the matched training arms, the guarded checkpoints had 6.22 pp and 12.49 pp less tissue-white saturation.

This supports the guard's intended effect in this pilot. It does **not** clear PPO for progression: the frozen Rave gain threshold was +0.010 per seed, and seed 5678 reached only +0.0081 against its same-checkpoint policy-off control. Also, absolute tissue-white fractions in guarded policy-on outputs remained 37.28% and 50.77%; the guard limits the policy's increase over zero-action and does not fix saturation already present in the generator output.

## MAPS metrics and tissue-white measurements

All metrics are means on the same 123 native-size development pairs. `on - off` compares the same checkpoint, same image noise seed (1234), with policy guidance enabled versus disabled. Tissue-white is the fraction of pixels inside the reference-IHC tissue mask where any predicted RGB channel equals 255.

| Seed | Training arm | SSIM on/off | PSNR on/off | FID on/off | Rave on/off | Rc on/off | Rp on/off | Tissue-white on/off | Δ white |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1234 | Guard (`0.01`) | 0.01391 / 0.01383 | 6.814 / 6.767 | 322.71 / 322.36 | 0.3218 / 0.3040 | 0.7541 / 0.7532 | −0.1106 / −0.1452 | 37.28% / 36.43% | +0.85 pp |
| 1234 | No guard (`0.999999`) | 0.01750 / 0.01506 | 7.406 / 6.854 | 352.56 / 346.12 | 0.3205 / 0.2586 | 0.7411 / 0.7279 | −0.1002 / −0.2107 | 43.50% / 32.59% | +10.92 pp |
| 5678 | Guard (`0.01`) | 0.01764 / 0.01729 | 6.530 / 6.437 | 321.00 / 328.99 | 0.2119 / 0.2038 | 0.7498 / 0.7509 | −0.3260 / −0.3433 | 50.77% / 50.06% | +0.71 pp |
| 5678 | No guard (`0.999999`) | 0.01975 / 0.01541 | 7.036 / 6.464 | 325.92 / 330.66 | 0.2307 / 0.2008 | 0.7290 / 0.7161 | −0.2677 / −0.3145 | 63.26% / 49.13% | +14.13 pp |

Against the same-checkpoint policy-off arms, SSIM, PSNR and FID stayed within their frozen limits in both guarded seeds. Rave improved by +0.0178 on seed 1234 and +0.0081 on seed 5678; the latter misses the +0.010 progression threshold. Rc and Rp did not decline by more than the allowed 0.010 in either seed.

## Run and provenance

- Training resumed from the existing `quality` checkpoints at group 1000 and continued each seed to group 2000. Both arms used the same training cache, data order, optimizer states, seed, batch size 1, BF16, and remaining schedule. Only the white-guard tolerance differed: `0.01` versus `0.999999` (the latter is the practical no-guard control; configuration validation requires a value below 1).
- The no-guard initial checkpoints are copies of the same seed-specific starting checkpoints with only `config.policy_white_tolerance` changed; model tensors and optimizer states were retained. No original checkpoint was overwritten.
- Training: RTX 5070 Ti, PyTorch 2.7.1+cu128, cache index SHA-256 `e4fd43d224a3fd721794bcbfe834919a79bd57a48acd9dbafec2260f05bce1cb`.
- Evaluation: four-step native 1024×1024 inference, FP32 with TF32 disabled, seed 1234, actual Fiji, and the same frozen development split (SHA-256 `b0ef81524ef92bcde827bc98946d68a96142e2a140a4057664f3a13996f622a3`). The 123 pair IDs are disjoint from training and prior evaluation IDs, but come from the same 16 reserved source prefixes used in the previous recheck.
- All eight evaluation arms produced 123 predictions, 123 per-image metric rows, and 123 rows in both Fiji measurement tables. Prediction-provenance hashes matched. Fiji returned exit code 1 for some invocations, but the completion marker and row-count/hash checks passed; this behavior is recorded rather than hidden.
- No weights or images are included in this artifact. The full local run is under `D:\2222\runs\joint_policy_guard_retrain_20261202`.

## Decision

Keep the guard in the PPO reward path. Do not advance this PPO configuration to a longer or formal run yet: seed 5678 missed the frozen Rave threshold, and the guarded output still has high absolute tissue-white saturation. The next useful change is an absolute saturation/brightness constraint or a generator-side correction, followed by the same matched two-seed evaluation. This retest alone does not establish a general image-quality improvement across sources.
