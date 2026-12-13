# Spatial DAB preflight result

Date: 2026-12-13 (Asia/Shanghai)

## Tested revision and environment

- Candidate branch: `fix/spatial-structure-dab-20261213`
- Candidate commit: `b60ac284541ca4f0abcd72ab3f963998a50e27e5`
- Worktree: clean before tests; no tracked files changed.
- Python: 3.12.4
- PyTorch: 2.7.1+cu128
- CUDA runtime: 12.8; CUDA available
- GPU: NVIDIA GeForce RTX 5070 Ti
- Candidate config SHA-256: `635438cd2305ebb9fc68098b7e9800be7f0c066d3695ebf64ec7e24e9afa1248`
- Training cache index SHA-256: `6819928e5488259264fbf99ac99169f1204aa1bbbcf81dd7e7c35387c763187e`
- Cache split counts: 4,642 train, 0 validation, 1,000 official test. The preflight did not read test images or rebuild the cache.

## Static and configuration checks

- `compileall`: passed.
- `git diff --check`: passed.
- Candidate config assertions: passed (`antialias_resampling=true`, `antialias_filter=binomial3`, `dab_alignment_max_shift=16`, `flow_objective=phase_regional_od_expression`, `policy_field_mode=regional`).
- The command in the execution document passes a string to `read_config`; this API expects a `Path`. Re-running the same assertions with `Path(...)` passed; no config was changed.
- The original source manifest hash matched the cache's recorded manifest hash. Only that manifest was made available to this isolated worktree; image files were not copied.

## Regression result

Full suite: **140 passed, 2 failed** (13.63 s on the final run).

1. `tests/test_dab_mass_reward.py::test_mass_reward_candidate_trains_saves_and_renders_through_cli[spatial_dab]` fails while constructing its reduced test config. The fixture sets `crop=32` and inherits `dab_alignment_max_shift=16`; config validation rejects this combination because the pooled alignment tile has fewer than 8 pixels remaining after shift borders. This is a test-fixture/configuration mismatch and must be corrected before the suite can pass.
2. `tests/test_spatial_dab.py::test_coarse_to_fine_alignment_finds_twelve_pixel_local_translation` fails its known-translation assertion. Expected `shift_xy=(-10, 12)` within 2 pixels; the maximum coordinate error was 11.112 pixels. This is a candidate alignment behavior failure, not a missing-data issue.

The first run also had three MAPS tests fail because the isolated worktree did not contain the ignored manifest; after supplying the hash-verified manifest, those tests passed. The final two failures remain reproducible.

## Training and image-quality stages

- 100-update CUDA smoke: **not run** because Stage 1 regression tests failed.
- Checkpoint save/restore: **not run**.
- Peak training memory and elapsed training time: **not measured**.
- FID/Rave: **not run**; a 100-update smoke checkpoint would not be suitable efficacy evidence in any case.
- Formal 50-epoch training: **not started**.

## Decision

Preflight **failed**. Do not advance this candidate to smoke or formal training until the small-config test fixture is made valid and the 12-pixel alignment regression is fixed and the full suite passes. This result verifies neither stripe reduction nor image-quality efficacy.
