# Afternoon PPO speed preflight status (2026-12-15)

## Completed on branch `2fc78e4`

- A detached worktree was created at the handoff commit `2fc78e41a4aa783239f608285cb90c52a3874e27` so the active formal-training checkout remained untouched.
- `python -m pytest -q`: **223 passed in 44.38 s** after restoring the tracked MIST manifest omitted by sparse checkout. The restored file matched Git blob `cd35d67cfa918e117d84995d7af19da315d9e493` exactly.
- `python -m compileall -q morphoflow_ihc scripts`: passed.
- `git diff --check origin/fix/palette-projection-risk-20261214..HEAD`: passed.
- The benchmark CLI imports correctly when `PYTHONPATH=.` is set as documented. An initial help invocation without that setting imported the older shared-workspace package; it was not a failure in the candidate branch.
- The three compared state-detail profiles share the same training objective and other configuration values. Their differences are confined to the counterfactual sampling/estimator fields: baseline full-step exact, uniform single-step exact, and uniform single-step frozen-flow control-variate with 0.25 exact correction probability.

The passing pytest output is archived at `artifacts/afternoon_gpu_preflight_20261215/pytest_stdout.log`.

## CUDA measurements deferred

The RTX 5070 Ti was not idle. Formal MIST-HER2 training process PID 34932 was active at the latest check, with the latest saved step at 66,000 (about 14.22/50 epoch-equivalents), GPU utilization about 93%, and 14.3/16.3 GiB in use. The handoff says to leave formal training unchanged and only benchmark on an idle GPU, so no CUDA timing was started.

Consequently this report contains no GPU comparison for complete joint-update speed, peak memory, PPO approximation error, or stability. The theoretical 15 → 10.5 → 9.375 logical velocity-call counts remain estimates from the handoff, not measured speedups. Resume the three-arm CUDA screen when the formal run releases the GPU, and keep each arm in a fresh output directory.
