# Code-level readiness check

Date: 2026-12-08 (Asia/Shanghai)
Branch: `fix/morphology-anchored-flow-20261207`
Verified code commit: `d58dac693687bee44fddf3f9b5e5af1d5db2caa2`
Current branch head during verification: `a2e2e6c49be9758688dbc13a63b0b633a5d1b87d`

## Automated checks

- Full pytest: **103 passed, 0 failed** in 13.07 seconds. The isolated worktree was temporarily linked to the canonical local `datasets/MIST_HER2/manifest.csv`, which the MAPS protocol tests require; the junction was removed after the run.
- `python -m compileall -q morphoflow_ihc scripts tests`: passed.
- `git diff --check`: passed.
- Formal CLI configuration and MAPS provenance checks: passed during the CUDA smoke run against the 4,642-pair official training cache.

## FP32 CUDA smoke run

- GPU: NVIDIA GeForce RTX 5070 Ti; PyTorch 2.7.1+cu128; CUDA 12.8.
- Config: `configs/mist_her2_formal_ppo1.json`, SHA-256 `ed0e22c652cd5659f622cf2c5a425d48287fd76e3dca1f0df3a5c4c59be8f879`.
- Protocol: `--maps-protocol`, 50-epoch schedule, seed 1234, batch 1, FP32, TF32 disabled; one group only for the smoke run.
- Cache index SHA-256: `6819928e5488259264fbf99ac99169f1204aa1bbbcf81dd7e7c35387c763187e`.
- Result: one GPU training group completed with finite Flow, PatchNCE, PatchGAN, and PPO values. A step-1 checkpoint was saved and reloaded; model, policy, Flow optimizer, critic optimizer, and PPO optimizer states were present.
- Smoke log and checkpoint are stored locally on `D:\2222\preflight_morphology_anchored_flow_20261208\`; no weights are included in Git.

Observed first-group values: CFM `0.45715`, PatchNCE `4.30652`, discriminator `0.68692`, generator adversarial `1.39140`. PPO `signal_fraction` was `0`; median reward spread was `3.52e-6` and mean absolute leave-one-out advantage was `4.07e-6`. The code completed normally, but this single group does **not** show that PPO has a useful or stable learning signal, and it does not establish image-quality efficacy.

## Objective and checkpoint compatibility

The current formal config has `policy_control_space=all` (default) and `flow_dab_mass_weight=0.0` (default). Therefore this formal run uses phase-regional CFM, PatchNCE, PatchGAN, and Full-path PPO; the optional endpoint DAB-mass term is disabled. The completed 50-epoch DAB-axis checkpoint on D: uses `policy_control_space=dab_only`, so it is not an exact-config resume for this run. The current run must start from scratch if this all-channel config is the intended target.

At the time this report was written, no full formal run had been started. The smoke run is an engineering check only; it is not a quality result or a replacement for the formal 50-epoch run.