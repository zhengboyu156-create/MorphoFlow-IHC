# Deferred bridge diagnostic CUDA preflight

Date: 2026-12-18 (Asia/Shanghai)

## Code change

The two bridge-expression-weight diagnostics are detached and returned as tensors during training, then included in the existing batched scalar transfer to CPU. Calls outside deferred logging continue to return Python floats. The bridge-loss objective and values are unchanged.

## Verification

- Focused tests: 19 passed (`tests/test_deferred_diagnostics.py`, `tests/test_contour_pilot.py`, `tests/test_reciprocal_batch.py`).
- Full regression: 267 passed (`E:\anaconda3\python.exe -m pytest -q`).
- `compileall` and `git diff --check`: passed.
- RTX 5070 Ti CUDA smoke: 5 joint updates completed using FP32, batch 1, retain-flow-activations 2. This is a short engineering smoke, far less than one epoch, and does not establish image quality or training efficacy.
- Training log contains `flow_expression_weight_max`, `flow_expression_weight_above_one_fraction`, and `flow_bridge_loss` as finite numeric values. Across the 5 updates, generator and critic skips were 0, non-finite gradients were 0, alignment fallbacks were 0, and PPO accepted 10 optimizer passes with no KL rollback.
- Exit code: 0. stderr was empty.

## Run provenance

- Code commit: `460cf403567fa9850b672d596d6179044d3474b9`
- Config: `configs/mist_her2_contour_pilot.json`
- Config SHA-256: `71ddf422582644749e10d70af98ce7675324f539e1240825beb8c0db88f2edab`
- Cache: `D:\2222\formal_mist_her2_ppo1_seed1234\cache\index.json`
- Cache index SHA-256: `6819928e5488259264fbf99ac99169f1204aa1bbbcf81dd7e7c35387c763187e`
- Output checkpoint: `D:\2222\deferred_diag_gpu_preflight_20261218\fixed_bridge_diagnostics\joint.pt`
- Checkpoint SHA-256: `CA95ECE6750D02C3B76890AA20DB6A01A30F205A226E52C177A657CFD799F77A`
- Raw stdout SHA-256: `4a6a871c96460db38150c9cbeadbea031fc6035bcaefc02e88d85f75b21d5645`
- GPU: NVIDIA GeForce RTX 5070 Ti, 16 GB

The checkpoint remains on D: and is not included in this Git artifact. The captured log is included here.
