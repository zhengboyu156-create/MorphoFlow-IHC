# Joint local verification results — 2026-12-01

## Scope and provenance

- Source code: `fix/joint-local-verification-20261130` at `67c55824d1e3b27d07e42b7431b3f554a7054db0`.
- Dataset: official MIST HER2 training cohort only; a fixed 128-pair development holdout was carved from the official 4,642-pair training cache. Official test metrics were not run in this experiment. The holdout spans 16 source prefixes; a prefix is not a verified patient identifier.
- Pilot split SHA-256: `13ce0525a802c9b0125b8a89ade1c95a5a16fc72666a86ae97c8150c985be69e`; train-cache index SHA-256: `e4fd43d224a3fd721794bcbfe834919a79bd57a48acd9dbafec2260f05bce1cb`; development-cache index SHA-256: `221544c2d3353705894126d3d7dcea57d7111776bc78507d09976f09e6471511`.
- Hardware/runtime: NVIDIA GeForce RTX 5070 Ti (16 GB), driver 591.74, Python 3.12.4, PyTorch 2.7.1+cu128, CUDA 12.8. Auto precision selected BF16.
- Matched arms: RGB-flow baseline (`rgb`), four-phase regional flow (`phase`), antialiased resampling (`antialias`), stain-space plus edge-aware PatchNCE (`quality`), an intermediate stain-space arm (`stain`), and a zero-action control (`zero`). 2 seeds × 3 cumulative budgets (250/500/1,000 groups) × 6 arms; each frozen evaluation uses 128 native 1024×1024 images and matched inference seed. `quality_off` is same-checkpoint inference with policy disabled.

## Integrity audit

- 36/36 training profiles reached their target group count; saved checkpoint hashes match the profile reports and evaluation manifests.
- All 6 seed/budget evaluations contain 128 unique cases per arm/variant; all arm case sets match within each evaluation, and the metrics audited as finite. No integrity errors were found.
- Two training profiles recorded `dirty=true` (`seed 1234`, RGB at 250 and 500 groups). These run-time source-state flags are retained in `training_profiles.jsonl`; those entries should be treated with provenance caution.
- No independently audited HER2 membrane pixel masks or ROI registration labels were available; annotation-based cell/membrane scoring remains unrun.
- Pseudonymous case keys in the CSV are HMAC-SHA256 identifiers generated with a random salt retained only in the local D-drive verification directory. Raw case IDs, images and model weights are not included in this commit.

## Exploratory efficacy snapshot at 1,000 groups

Deltas are left arm minus right arm. Negative is lower for MAE and stripe excess; edge cosine and RGB marginal distance are reported separately. Values are per seed, not pooled across seeds.

| Seed | Contrast | Amount MAE 128 Δ | Support MAE 128 Δ | Stripe excess Δ |
|---:|---|---:|---:|---:|
| 1234 | `phase_minus_rgb` | -0.0265362 | -0.000887164 | -0.000364042 |
| 1234 | `antialias_minus_phase` | -0.0262916 | -0.000814747 | -0.000495944 |
| 1234 | `stain_minus_antialias` | -0.0626005 | +0.0380526 | -3.40197e-05 |
| 1234 | `quality_minus_stain` | +0.026893 | -0.000269281 | +4.1795e-05 |
| 1234 | `quality_minus_quality_off` | -0.0282742 | -0.0125233 | -7.88686e-06 |
| 1234 | `quality_minus_zero` | -0.0223884 | -0.015299 | -1.10064e-05 |
| 5678 | `phase_minus_rgb` | +0.000571503 | -0.000816631 | -6.93523e-05 |
| 5678 | `antialias_minus_phase` | -0.00096832 | +0.00136583 | -0.000182444 |
| 5678 | `stain_minus_antialias` | -0.100423 | +0.0216851 | -0.000106285 |
| 5678 | `quality_minus_stain` | -0.00619214 | -0.00194994 | +6.89268e-05 |
| 5678 | `quality_minus_quality_off` | -0.0406656 | -0.0199586 | -4.10253e-06 |
| 5678 | `quality_minus_zero` | -0.0282743 | -0.0161402 | -6.50984e-05 |

Reading: the quality arm versus its same-checkpoint policy-off inference and versus the zero-action control lowers both regional MAEs in both seeds at 1,000 groups. This is a short exploratory signal, not proof of general effectiveness. The stain-space arm lowers amount MAE but raises support MAE and changes RGB distribution substantially; stain-space alone should not be treated as a net improvement. Phase and antialias reduce the stripe statistic across these seeds, while amount/support and appearance directions are mixed. The 250/500 checkpoints show cross-budget variability.

## Historical stripe replay

Same-seed replay reproduced the historical output exactly (RGB01 MAE 0). Disabling the policy changed pixels (MAE 0.03407) while the 8-row stripe statistic remained about 0.2694 versus 0.2696 historically. Antialiasing changed the output substantially (MAE 0.09452) and reduced that statistic to about 0.1982, but visible/statistical stripe signal remained. This points away from PPO as the sole cause and suggests a resampling/flow-path contribution; it does not establish the root cause or fix the artifact.

The inspected stripe example originated in the official test-output directory and was replayed for qualitative debugging. It is not included in the 128-pair development metrics. Because this test example was inspected during debugging, any final confirmatory test report must disclose that exposure; do not use this single example to claim test-set performance.

## GPU smoke profile

- 8-group auto-precision training smoke completed; peak allocated/reserved GPU memory was about 1.57/2.03 GB. FP32 completed at about 2.04/2.39 GB. These are short profiling runs, not full-resolution throughput estimates.
- One native 1024×1024 inference profile took about 1.34 s with policy and 1.22 s with policy disabled; peak allocated memory was about 1.67/1.69 GB.

## Decision

**This is not a formal-training release gate.** The pilot was not preregistered with minimum effect and side-effect thresholds before validation outcomes were inspected; only two seeds and 128 development images were used, and patient identity is unverified at the source-prefix level. Results support continuing controlled validation, not claiming all innovations are effective. Formal 50-epoch training was not started. The official test set should be reserved for one locked final evaluation, with the previously debugged test example clearly disclosed or excluded from confirmatory aggregation.

## Files

- `paired_metrics_pseudonymized.csv`: per-case metrics across all 6 arms, 2 seeds and 3 budgets; case IDs are salted HMAC keys.
- `training_profiles.jsonl`: sanitized run status, source/config/cache/checkpoint hashes, precision, hardware and duration; includes source dirty flags.
- `evaluation_summaries.json`: per-seed/budget paired-comparison summaries and split/cache provenance.
- `gpu_profile.json`: sanitized CUDA/precision smoke measurements.
- `stripe_replay_summary.json`: sanitized historical stripe replay evidence.
