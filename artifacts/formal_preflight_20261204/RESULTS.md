# Formal-config preflight (2026-12-04)

## Changes

`mist_her2_formal_ppo1.json` now matches the current Full-path candidate config: 16 px phase-regional CFM, stain-space flow, inward OD gradient, anti-aliased resampling, edge-aware PatchNCE, and continuous Full-path PPO settings. The white-CFM ablation config was aligned with the quality config so its only method difference is `flow_objective`. The RGB/white-CFM validation test now constructs an explicitly invalid RGB config rather than relying on the formal config being RGB.

## Preflight result

- Targeted white-CFM tests: **4 passed**. Full regression suite: **72 passed**. Compile and `git diff --check`: passed.
- On RTX 5070 Ti / PyTorch 2.7.1+cu128, the formal two-stage entrypoints completed 3 Flow updates and 3 Full-path PPO groups in BF16. All reported losses and KL values were finite; PPO completed 6 optimizer passes with no KL rollback. Flow peak: 1.45 GiB allocated / 1.89 GiB reserved; PPO peak: 1.48 GiB allocated / 1.82 GiB reserved.
- Native 1024×1024 full-image inference completed with policy enabled from a training-split H&E cache image and wrote an RGB uint8 PNG plus DAB map. Peak: 1.50 GiB allocated / 2.71 GiB reserved.
- The full official training cache was read-only: 4,642 unique entries, all marked train; no official test images were used. Its index and manifest hashes are in `provenance.json`.

## Scope

This establishes configuration validity and the short Flow→PPO→1024 inference chain. It does **not** establish image-quality efficacy, full-run stability or the final MAPS result. The official 40+10 schedule and 1,000-pair test evaluation were not run. No checkpoint or image was committed; sanitized logs and hashes only are included.
