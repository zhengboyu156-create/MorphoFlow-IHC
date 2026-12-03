# Full-path counterfactual local validation

## Decision

**Do not advance Full-path counterfactual PPO to a longer or formal training run.** Both matched seeds failed the frozen Rave gate. Seed 1234 also failed FID, Rc and the tissue-white guard. Seed 5678 improved FID but still failed Rave. The inference-time policy-on/off differences were negligible for all four checkpoints. The two-seed, 1,000-group experiment and all eight MAPS evaluations are complete; no official test image was used.

## Design and split

- Source code started at commit `93e8a09034383111e76b7221cdaa434e4b1af8f6`. The candidate and guarded config differ only in `policy_trajectory_mode`.
- Two matched arms per seed: `counterfactual_gamut_guard` (existing time-local mode) and `full_path_counterfactual` (leave-one-step-out mode). Seeds `1234` and `5678`; each arm ran 1,000 groups, batch 1, FP32, with the 50-epoch schedule and no time limit. This is about 0.29 pass over the 3,424-pair training cache, not a 40+10 or full-epoch run.
- Development evaluation used 123 native 1024×1024 pairs from 16 reserved source prefixes. The frozen split audit showed 3,424 training-cache pairs from 45 prefixes, zero pair-ID and prefix overlap, and exclusion of prior development IDs. Prefixes are only split keys; patient identity was not independently verified.
- The fixed-checkpoint gate enumerated all 16 masks over four Euler steps on the same 123 pairs. Full-policy reward increased `0.016091`; the sum of singleton effects was `0.016318`; residual was `-0.000227` (absolute mean `0.000315`). Residuals were negative for 14/16 source-prefix means and positive for 2. This small, mostly antagonistic interaction met the pre-training mechanism gate but did not predict image-quality benefit.

## Frozen screening rules

The rules were recorded before quality evaluation in `screening_rules.md`, reusing the development gates frozen at commit `f143e895eee39fc52d61b902d4c9d39869c03b8b`. Full-path policy-on must beat guarded policy-on in **each seed** by at least `+0.010` Rave, while Rc/Rp may each fall by no more than `0.010`, SSIM by no more than `0.005`, PSNR by no more than `0.20 dB`, FID may rise by no more than `2.0`, tissue-white fraction by no more than `0.010`, and H&E edge cosine by no more than `0.005`. Both seeds must pass. These are engineering screening limits, not clinical thresholds.

## MAPS results

All conditions: `n=123`, native 1024×1024, same frozen split and inference seed 1234. FID used the same verified Inception weights. Fiji used the direct macro with uncalibrated OD; each reference and generated table had its 123-row completion marker and exact 123 unique stems. Fiji returned exit code 1 for each side, but the evaluator accepted results only after these completeness and geometry checks passed.

| Arm | Seed | Policy | SSIM ↑ | PSNR ↑ | FID ↓ | Rc | Rp | Rave ↑ | Tissue white |
|---|---:|:---:|---:|---:|---:|---:|---:|---:|---:|
| Guarded time | 1234 | on | 0.008291 | 7.7447 | 329.716 | 0.460594 | 0.122146 | 0.291370 | 54.23% |
| Guarded time | 1234 | off | 0.008290 | 7.7446 | 329.708 | 0.460586 | 0.122010 | 0.291298 | 54.23% |
| Full path | 1234 | on | 0.008245 | 7.8524 | 335.083 | 0.437162 | 0.122393 | 0.279778 | 55.73% |
| Full path | 1234 | off | 0.008244 | 7.8521 | 335.087 | 0.437148 | 0.122236 | 0.279692 | 55.73% |
| Guarded time | 5678 | on | 0.008170 | 7.9478 | 325.550 | 0.439438 | 0.213458 | 0.326448 | 54.95% |
| Guarded time | 5678 | off | 0.008170 | 7.9476 | 325.559 | 0.439429 | 0.213409 | 0.326419 | 54.95% |
| Full path | 5678 | on | 0.008144 | 7.9122 | 322.528 | 0.434378 | 0.207409 | 0.320893 | 54.89% |
| Full path | 5678 | off | 0.008143 | 7.9121 | 322.536 | 0.434373 | 0.207410 | 0.320892 | 54.89% |

### Paired full-path-on minus guarded-on

| Seed | ΔRave (need ≥+0.010) | ΔRc (need ≥−0.010) | ΔRp (need ≥−0.010) | ΔSSIM (need ≥−0.005) | ΔPSNR (need ≥−0.20) | ΔFID (need ≤+2) | Δwhite (need ≤+1pp) | ΔH&E edge cosine (need ≥−0.005) | Result |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| 1234 | −0.01159 **fail** | −0.02343 **fail** | +0.00025 pass | −0.000046 pass | +0.108 pass | +5.368 **fail** | +1.501pp **fail** | +0.000714 pass | **Fail** |
| 5678 | −0.00556 **fail** | −0.00506 pass | −0.00605 pass | −0.000027 pass | −0.036 pass | −3.021 pass | −0.059pp pass | +0.000088 pass | **Fail** |

The Full-path arm failed the required Rave gain on both seeds. Seed 1234 also regressed FID, Rc and tissue-white fraction; seed 5678's FID improvement did not compensate for the Rave failure. Neither seed qualified for advancement.

### Same-checkpoint policy switch

Turning policy on changed Rave by only `+0.000072` (guarded/1234), `+0.000086` (full-path/1234), `+0.000030` (guarded/5678), and `+0.000002` (full-path/5678), all far below the frozen `+0.010` gain. Tissue-white changes were also negligible. This means the saved policy had little measurable inference-time contribution in these 1,000-group checkpoints; it is not evidence that PPO helped the generator.

### Visual spot check

A six-panel check of one frozen pair showed highly noisy, speckled predictions in all four checkpoints rather than convincing IHC-like morphology. This is one pair, so it is a qualitative warning rather than a cohort-level claim. The local contact sheet is retained at `D:\2222\runs\full_path_counterfactual_validation_20261203\seed1234_visual_spotcheck_local.png` and is not uploaded.

## Training and runtime

All four jobs reached exactly 1,000 groups with `target_reached`; logs contain no NaN/Inf. Approximate wall times were 10.9–11.4 minutes per arm (about 44 minutes total). The logged progress snapshots show frequent zero `signal_fraction`, `accepted=0`, and feasibility rejection of 1.0, with occasional nonzero snapshots. These are sampled group records, not cumulative update rates; do not infer total accepted updates from the snapshots alone.

Environment: Python 3.12.4, PyTorch 2.7.1+cu128, CUDA 12.8, RTX 5070 Ti (16,303 MiB reported total); scikit-image 0.26.0, SciPy 1.17.1, pytorch-fid 0.3.0, OpenCV 5.0.0. ImageJ/Fiji core jar `ij-1.54p.jar`; direct Fiji macro hashes and launcher hash are in `matched_pilot_summary.json`. During sampled checks, GPU memory was around 4.0–4.4 GiB; peak allocator memory was not instrumented, so no peak claim is made. Each evaluation took about 2.9–3.3 minutes.

## Code checks and fixes

- Before fix, full tests passed 67 tests, but the interaction diagnostic exited with `TypeError` after writing its outputs: `flush=True` had been passed to `json.dumps`.
- Fixed output flushing in `scripts/diagnose_policy_step_interactions.py` and added a JSON-output regression test in `tests/test_joint_local_verification.py`.
- After fix: affected test file 5/5 passed; full suite 68/68 passed in 15.19s. Compilation and `git diff --check` passed before the GPU pilot.
- Diagnostic first/fixed reruns had byte-identical CSV and summary SHA-256. The diagnostic's per-pair CSV, evaluation per-image CSVs, source IDs, prediction images and all four checkpoints remain local; none are included in Git.

## Artifacts and limits

`matched_pilot_summary.json` holds aggregate metric values, deltas, thresholds, Fiji coverage, code/config/cache/split/checkpoint hashes and run logs' sampled update records. Per-image files and checkpoints stay under `D:\2222\runs\full_path_counterfactual_validation_20261203`. No official 1,000-pair test, full 40+10 training, or independent-source/patient validation was run. Results therefore reject this candidate at the current pilot gate; they do not establish that every future Full-path variant must fail.
