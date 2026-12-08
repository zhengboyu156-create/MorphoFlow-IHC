# Corrected stain-palette preflight

The old all-channel run was preserved and stopped. The new formal profile passed configuration validation, the full repository test suite, an FP32 CUDA training smoke on the official training cache, checkpoint loading, and native 1024×1024 RGB inference from a training-cohort H&E image.

This proves that the selected configuration is the one loaded and that its training/inference paths run. It is **not** evidence that the image style or DAB ordering is fixed: the smoke stopped within epoch 1, and the policy changed the output negligibly at cold start.

| Check | Result |
|---|---|
| Regression tests | 105 passed (24 targeted profile/loss/path tests) |
| Code compile and diff check | Passed |
| Old all-channel config guard | Rejected, as expected |
| FP32/CUDA train path | Passed; finite CFM, PatchNCE, critic, and adversarial losses |
| Effective profile | H/DAB palette projection on; DAB-only full-path PPO; endpoint DAB mass term off |
| Native-size inference | 1024×1024 RGB passed |
| Formal 50-epoch restart | Pending this preflight record; launch from initialization only |

Config and checkpoint hashes, cache identity, runtime, PPO diagnostic, and output hash are in `summary.json`. Logs are retained as text. The preflight checkpoint and generated PNG remain on D: and are not uploaded.
