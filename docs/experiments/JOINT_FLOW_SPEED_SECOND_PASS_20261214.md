# Joint training speed work, second pass

This follow-up builds on commit `5e6295bdda0e4cd0846d5e063593c35abf334e59`. It keeps the flow objective, PPO reward and update schedule, random draws, optimizer steps, and checkpoint format unchanged. It reduces Python/GPU synchronization and duplicate deterministic work.

The matched-activation RTX 5070 Ti results and A/A numerical-drift control are recorded in [the GPU speed report](JOINT_FLOW_GPU_SPEED_RESULTS_20261214.md). The benchmark uses equal activation retention in baseline/candidate/repeat; do not use the earlier retention-0 versus retention-3 timing to attribute the second-pass gain.

## Changes

- Stack the per-step PPO means and actions, then evaluate their independent Normal log probabilities in one call. Random-number draws remain in the original order.
- Reuse the policy mean computed after a PPO optimizer pass as the next pass's forward result. `VelocityPolicy` contains convolutions and SiLU only, so it has no dropout or running-statistic state to invalidate reuse.
- Keep training diagnostic scalars on the device between report intervals. A bounded list is reduced and transferred once at a report, avoiding per-group scalar reads and tiny per-group accumulation kernels. The fallback path for Python-valued diagnostics remains supported.
- Skip PatchNCE range reductions only for indices produced immediately by `torch.randperm`; caller-supplied indices retain their range validation.
- Expose `--workers` in the benchmark command so the local GPU machine can measure data-loader overlap without changing the training default.

No image-quality metric has been measured for this pass. Exact short-run weight equality supports implementation equivalence for the measured batch sequence; it does not establish equal full-run FID or Rave.

## Verification in the current environment

Environment: PyTorch 2.7.1 CPU, CUDA unavailable. The small smoke cache contains four training pairs; its 96 px crop does not exercise the 512 px activation-checkpointing path.

- Full test suite: **152 passed**.
- `compileall` and `git diff --check`: passed.
- Same seed, same four-pair cache, same 96 px configuration, FP32, 8 measured groups after 2 warmups. Baseline `5e6295b`: **2.69135 s/group**; candidate: **2.58528 s/group**, a **4.10%** measured speed ratio on this CPU run. This is a short, small-cache result and is not a reliable GPU or end-to-end speed estimate.
- All **1,016** model, policy, critic, and optimizer checkpoint tensors were bit-identical (`different_tensors=0`, maximum difference `0`). The compared training log rows were identical.
- A CPU attempt to benchmark data-loader workers could not start workers because this execution environment denies the local sockets used by PyTorch multiprocessing (`PermissionError: Operation not permitted`). This is an environment limitation; worker performance remains unmeasured here.

## Local GPU check

Run from the repository root on the RTX 5070 Ti host, using the same verified 4,642-pair training cache as the previous preflight. `index.json` must match the cache SHA-256 in that run's launch record. These commands compare the previous commit with this candidate; they do not start a long training run or evaluate official test images.

```powershell
git fetch origin perf/streamline-joint-step-20261214
if ($LASTEXITCODE -ne 0) { throw "Fetch failed" }
$Work = Join-Path 'D:\2222' ("morphoflow-speed-second-pass-" + (Get-Date -Format yyyyMMdd-HHmmss))
git worktree add --detach $Work FETCH_HEAD
if ($LASTEXITCODE -ne 0) { throw "Worktree failed" }
Set-Location -LiteralPath $Work
$Cache = 'D:\2222\REPLACE_WITH_VERIFIED_CACHE_PATH'
$Out0 = Join-Path 'D:\2222' ("morphoflow-speed-workers0-" + (Get-Date -Format yyyyMMdd-HHmmss))
python -m scripts.benchmark_joint_speed --cache "$Cache" --output "$Out0" --maps-protocol --device cuda --retain-flow-activations 3 --workers 0 --steps 16
if ($LASTEXITCODE -ne 0) { throw "Inspect baseline/candidate logs and summary in $Out0" }
$Out4 = Join-Path 'D:\2222' ("morphoflow-speed-workers4-" + (Get-Date -Format yyyyMMdd-HHmmss))
python -m scripts.benchmark_joint_speed --cache "$Cache" --output "$Out4" --maps-protocol --device cuda --retain-flow-activations 3 --workers 4 --steps 16
if ($LASTEXITCODE -ne 0) { throw "Inspect baseline/candidate logs and summary in $Out4" }
```

Read `summary.json` in both output folders. Each run includes a baseline, candidate, and repeated baseline (A/A control), all using fresh processes and the same seed/config/cache **and the same `--retain-flow-activations` value**. This isolates the second-pass changes from the earlier activation-retention optimization. Exact checkpoint equality is reported, but separate CUDA runs can drift even with identical code. Compare `checkpoint.different_tensors`, `checkpoint.max_abs_difference`, and logged-field differences for A/B against `baseline_repeat_checkpoint` and the A/A log comparison. If A/B drift exceeds the observed A/A drift, or any safety event/nonfinite appears, do not use the candidate for the long run until explained. A single A/A repeat is a diagnostic bound, not a statistical guarantee.

Compare `baseline.seconds_per_group` and `candidate.seconds_per_group` to assess the code change. Compare the candidate timings in the workers 0 and 4 output folders to choose the loader setting; keep `--workers 0` if four workers do not consistently improve throughput. The benchmark reports allocated and reserved CUDA peaks. Training logs, checkpoints, cache identity, seed, and effective config are compared automatically; a numerical difference is recorded for review rather than making a bitwise-only assertion that CUDA may not satisfy across independent processes.

The crop sampler assigns each sample a deterministic crop seed before the worker loads it, so the worker count should not change which pixels are selected. The benchmark still verifies the candidate against its baseline at each setting. Short-run equivalence is an engineering guard, not proof that end-of-training image quality cannot vary due to GPU nondeterminism.
