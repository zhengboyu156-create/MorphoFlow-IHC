# Sensitivity PPO formal candidate: clean restart (2026-12-16)

## Correction

The sensitivity-estimator candidate must be trained independently from random initialization. The previous process incorrectly resumed an earlier checkpoint and is not the formal result for this method. That continuation was stopped at its latest valid saved checkpoint, step 89,001, and is retained only as a local transition diagnostic at:

`D:\2222\archive_transition_sensitivity_resume_20261216\formal_step89001_transition_only.pt`

SHA-256: `955CF20B977EA72A517BB8AE4FF3D863634806FB1740A0539637E5761003CCB5`.

It was not used to initialize the new run.

## Fresh run

- Source branch: `run/sensitivity-formal-resume-20261215`
- Source commit at launch: `3b0a28f5676f0527a2221aabc94af102c5d7a4c5`
- Config: `configs/mist_her2_spatial_dab_sensitivity_resume.json`
- Config file SHA-256: `3b9aa6cb40931564fbb09ce3edac9d3e70a2ec46a0830b3d95912d8b02fe4458`
- Effective config SHA-256: `2a2395810da6fc657af0eb6defe7910891ebc5a17444536aff642fce74526d9c`
- Estimator: `frozen_flow_cv`; sampling: `uniform`; exact correction probability: `0.25`
- Dataset: MIST-HER2, 4,642 training pairs; cache index SHA-256 `6819928e5488259264fbf99ac99169f1204aa1bbbcf81dd7e7c35387c763187e`
- Training manifest SHA-256: `bba26774d5047b08607e592c7bd01055106174475e1ba7c82d76c67277098ff0`
- Cache manifest SHA-256: `bd667a845ddf15071815c6f31a042d190abc353ecf2c14f5cfc5f6d8c6695571`
- Schedule: 50 epochs, 10 decay epochs, target 232,100 groups; seed 1234; batch 1; workers 4; FP32; TF32 off; save every 500 groups; retain-flow-activations 3; MAPS protocol.
- Start command omitted `--resume`; checkpoint was absent at launch.
- Output: `D:\2222\formal_mist_her2_spatial_dab_sensitivity_seed1234_from_scratch_20261216`
- Start time: 2026-12-16 01:02:12 +08:00
- Process ID at launch: 31108

## Launch verification

At the first live check, the log recorded `event=start`, `groups=0`, `target=232100`, and the expected effective config hash. The first optimizer update completed and was logged at `groups=1`; the process remained alive and stderr was empty. GPU was an RTX 5070 Ti; one snapshot after the first update showed 13,994 MiB / 16,303 MiB allocated and 89% utilization. This snapshot is not a steady-state benchmark.

No image-quality claim is made from this startup check. Runtime ETA will be recalculated from sustained fresh-run throughput rather than inherited from the resumed process. Weights and generated images are not included in this Git record.
