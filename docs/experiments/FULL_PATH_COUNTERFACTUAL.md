# Full-path leave-one-step-out policy candidate

This is an isolated research candidate following the mixed two-seed result for the `counterfactual_time` pilot. It does not replace the single-step MAPS configuration and has not been shown to improve the final image metrics.

## Rationale and scope

The hypothesis is that the value of an action at one flow time depends on actions at other times because each intervention changes the state seen by later policy decisions. The current random single-time intervention estimates a local marginal effect with a mean-policy suffix; it does not measure every action's contribution in the same stochastic full-policy trajectory. The candidate compares one complete sampled trajectory with `K` paired trajectories, each removing exactly one action and recomputing its suffix.

This is a specific credit-assignment hypothesis, not a claim that reinforcement learning plus flow matching or stepwise credit assignment is itself new. If a fixed-checkpoint all-mask diagnosis shows little or no interaction between time-step actions, this candidate's motivating premise is weakened and it should not be promoted.

## Current evidence: failed pilot gate

The 2026-12-03 local pilot completed two seeds at 1,000 groups per arm, then evaluated four checkpoints with policy on/off on the same 123-pair development cohort. Full-path Rave was lower than guarded `counterfactual_time` by `0.0116` and `0.0056`; both seeds missed the preregistered `+0.010` gain gate. Seed 1234 also exceeded the FID and tissue-white regression limits. Same-checkpoint policy-on/off Rave deltas were only `0.000002` to `0.000086`. The all-mask residual was small (`-0.000227` mean; `0.000315` mean absolute), while logged PPO signal was zero at most sampled checkpoints and feasibility rejection was usually 1.0. The full report is [here](https://github.com/zhengboyu156-create/MorphoFlow-IHC/blob/run/full-path-counterfactual-validation-20261203/artifacts/full_path_counterfactual_validation_20261203/RESULTS.md).

Each 1,000-group run covered only about `0.29` pass over its 3,424-pair training cache. This leaves final generator convergence unresolved, but it does not erase the failed comparative gate or establish that longer training will help. The next step is a matched one-pass screen with a zero-action training arm and cumulative PPO diagnostics; the candidate must continue to beat the frozen gates before any longer run.

## Fixed-checkpoint interaction diagnosis

Run on a frozen development split, with no training or threshold tuning:

```bash
python scripts/diagnose_policy_step_interactions.py \
  --checkpoint "$CHECKPOINT" \
  --cache "$CACHE" \
  --split "$PILOT_SPLIT" \
  --output "$RUN/step_interactions" \
  --device cuda
```

The script uses the same crop seed and initial noise for all `2^K` policy masks per pair and reports terminal regional reward, fine-scale support, tissue-white fraction, and the all-step reward interaction residual. It records checkpoint, cache, and split provenance. This diagnostic does not compute SSIM, PSNR, FID, or Fiji Rave and is not an efficacy test.

## Candidate training

The previous hard-gated full-path implementation failed its pilot. The revised `configs/mist_her2_full_path_counterfactual.json` keeps the same leave-one-step-out rollout but disables per-step gamut projection and removes feasibility rejection, near-tie skipping, and KL rollback. Fine-scale support and tissue-white regressions produce a continuous quality weight with a positive floor. Reward spread produces a continuous signal-confidence weight; every finite batch still executes the configured PPO passes. A tied reward batch has no reward-derived action preference even though the optimizer step runs.

The runtime is not assumed to be cheaper: for `K=4`, one full path plus all ablated suffixes can require `K + K(K+1)/2 = 14` policy-controlled Euler transitions, before any metric overhead. Measure wall time and peak memory on the target GPU.

The updated candidate can set `policy_control_space=dab_only` to restrict the policy's direct control to the DAB coordinate while keeping the same trajectory, reward, and generator losses. The historical all-channel base was `configs/mist_her2_formal_ppo1.json`. The current formal restart profile `configs/mist_her2_formal_ppo1_stain_palette.json` already uses DAB-only control and also enables the stain-palette and OD-detail settings. The earlier `mist_her2_formal_ppo1_dab_axis_pilot.json` remains a historical single-factor candidate, not the active formal recipe. This does not reduce the number of U-Net trajectory evaluations, though the PPO action likelihood has one channel instead of three. It is a targeted hypothesis about reward/control mismatch, not a verified fix for whitening or a guarantee of better FID/Rave. A small same-seed, same-budget comparison against the three-channel configuration is the minimum evidence needed before promoting it.

The revised optimizer and soft weights change all PPO runs, so historical checkpoints are not a matched baseline. Use the new local execution plan to compare zero-action training, soft `counterfactual_time`, and soft `full_path_counterfactual` from the same initial checkpoints, cache, batch order, and budget. The time/full-path pair should differ only in credit assignment and use identical soft weights and action limits. This is a pilot, not a formal-training authorization.

```bash
python -m morphoflow_ihc train-joint \
  --cache "$TRAIN_CACHE" \
  --config configs/mist_her2_full_path_counterfactual.json \
  --groups 1000 --epochs 50 --batch 1 --seed 1234 \
  --amp fp32 --no-time-limit --output "$RUN/full-path-seed1234.pt"
```

Repeat with seed `5678`. Evaluate all checkpoints on the exact same frozen, source-disjoint development pair list with fixed crop/noise seeds. Record SSIM, PSNR, FID, Fiji Rave, tissue-white clipping, runtime, and peak GPU memory; freeze thresholds before running the screen.

## Validation gate

First inspect the fixed-checkpoint mask interaction results. Then compare zero-action, single-step PPO, current `counterfactual_time`, and this candidate with the same source-disjoint development pairs, two or more seeds, identical initialization, order, group budget, precision, and checkpoint selection. Freeze the acceptance thresholds before examining outcomes. Report SSIM, PSNR, FID, Fiji Rave, tissue-white clipping, source-prefix uncertainty, runtime, and peak GPU memory. Do not use MAPS's official test set for development decisions. The current MAPS v1 guard permits only its locked `single_step` mode.
