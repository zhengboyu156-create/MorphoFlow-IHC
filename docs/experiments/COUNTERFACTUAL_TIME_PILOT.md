# Counterfactual flow-time policy pilot

## What changed

`configs/mist_her2_counterfactual_time.json` selects the experimental `counterfactual_time` policy mode. It keeps the quality configuration and existing three generator objectives; its only method change is PPO credit assignment along the Euler trajectory.

For a training pair and one fixed noise sample, sample one Euler index `k` uniformly. The prefix before `k` follows the current policy mean. At `k`, sample the candidate actions and render each complete continuation while later steps follow the current policy mean. Render one paired no-op continuation with only the selected action replaced by zero. For candidate `i`, its terminal counterfactual advantage is anchored by

\[
A_{i,k}=R(\hat y_{a_{i,k}})-R(\hat y_{0,k}),
\]

where both final images share the H&E, initial noise, prefix, and later policy-mean actions. The PPO group normalization includes the no-op return, so candidate actions are compared with both each other and no intervention. The reward is the existing coarse MorphoFlow regional DAB support/amount score. No score is assigned to noisy intermediate flow states.

At inference the time-conditioned policy mean is applied at every Euler step. The selected-time counterfactual during training measures the marginal value of changing one step in the context of the other current-mean actions. This is a proposed credit-assignment mechanism; applying every learned mean at inference remains an empirical assumption and must pass the matched policy-on/off evaluation.

This mode does not use StainNFT's two-stage post-training, curriculum gates, UNI2 reward, or multiscale OD rewards as training objectives. The StainNFT-inspired OD diagnostics in `evaluate_maps` are evaluation-only. The current protocol locks `single_step` for MAPS v1 and rejects the experimental mode under `--maps-protocol`.

## Follow-up to the 2026-12-03 GPU pilot

The matched two-seed pilot improved Rave over single-step PPO by 0.0186 and 0.0227, but it failed the frozen FID gate on seed 1234 (+5.45) and the relative tissue-white gate versus zero action on both seeds (+1.05 and +1.39 percentage points). The full report and machine-readable record are [here](https://github.com/zhengboyu156-create/MorphoFlow-IHC/blob/run/counterfactual-time-pilot-20261203/docs/experiments/COUNTERFACTUAL_TIME_PILOT_GPU_20261203.md) and [here](https://github.com/zhengboyu156-create/MorphoFlow-IHC/blob/run/counterfactual-time-pilot-20261203/docs/experiments/COUNTERFACTUAL_TIME_PILOT_GPU_20261203.json).

The implementation exposed a policy-budget mismatch: single-step inference integrates one bounded velocity correction, while temporal inference integrates a bounded correction at every Euler interval. The regional DAB reward also has no term for the RGB-to-8-bit white boundary, so a candidate can improve its reward while adding clipped channels. These facts plausibly explain the observed trade-off, but per-pixel causal attribution was not available in the report. The new `mist_her2_counterfactual_gamut_guard.json` config enables (1) a per-step correction scaled by `1 / ode_steps`, matching the nominal integrated budget of the single-step controller, (2) a per-step optical-density safety projection, and (3) a candidate feasibility gate that retains the existing PPO reward only when fine-scale DAB support and tissue-white fraction are no worse than the matched no-op. The gate adapts StainNFT's anti-reward-hacking principle at the action-selection level; it does not add a reward term, generator loss, or staged post-training phase.

The GPU pilot measured 9.0–9.5 min per 1,000 groups for temporal mode and 9.5–10.3 min for single-step; this small run showed no extra temporal-mode cost but is not a speed comparison. It also measured tissue-white around 55–57% in all arms, including zero action. The action guard targets the *policy-added* clipping; the high absolute rate is a separate generator/data-path issue and must be tracked independently. The existing `phase_regional_white` CFM variant is a separate candidate and should be tested in a distinct matched ablation, not silently mixed into the gamut-guard comparison.

## Validation plan

Use a frozen source-disjoint development cache and the same base configuration, initialization seed, group budget, pair order, batch size and precision for all arms. Include `single_step`, unguarded `counterfactual_time`, gamut-guard-only, full feasibility-gated `counterfactual_time`, and zero-action arms to isolate each safeguard. Use two seeds and the previously frozen quality and white-clipping rules. Do not tune thresholds on these evaluation results.

Example pilot setup on the GPU workstation (replace paths with the already frozen split/cache):

```bash
python -m pytest -q
python -m morphoflow_ihc train-joint --cache "$TRAIN_CACHE" --config configs/mist_her2_quality.json --groups 1000 --epochs 50 --batch 1 --seed 1234 --amp fp32 --no-time-limit --output "$RUN/single-step.pt"
python -m morphoflow_ihc train-joint --cache "$TRAIN_CACHE" --config configs/mist_her2_counterfactual_time.json --groups 1000 --epochs 50 --batch 1 --seed 1234 --amp fp32 --no-time-limit --output "$RUN/counterfactual-time.pt"
```

Repeat at seed 5678 and include matched zero-action controls. Evaluate the same held-out pairs with `scripts.evaluate_maps` and retain per-image results. Compare the frozen MAPS SSIM, PSNR, FID and Rave thresholds, supplementary DAB global/histogram/multiscale diagnostics, tissue white clipping, and same-checkpoint full-trajectory policy-on/off differences. Report step coverage and wall time. The prior GPU pilot showed no added temporal-mode wall time at 1,000 groups; the guarded candidate still needs measurement.

## Evidence status

CPU tests exercise time conditioning, sampled-step counterfactual rewards, no-op-anchored PPO updates, legacy checkpoint migration, one joint optimizer update and temporal inference. Guard tests verify that the integrated correction budget matches single-step and the safety projection cannot introduce per-step white clipping relative to the uncorrected Euler step. These establish code-path properties only. The 2026-12-03 GPU pilot established mixed efficacy for the unguarded candidate, not for the guarded version. The guard does not guarantee that later state-dependent base velocities will preserve whole-trajectory clipping rates. Source-generalization, clinical membrane localization, and guarded efficacy are not established. Do not use this candidate for formal training until a matched GPU pilot passes the frozen gates.
