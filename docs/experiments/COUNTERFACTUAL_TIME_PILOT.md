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

## Validation plan

Use a frozen source-disjoint development cache and the same base configuration, initialization seed, group budget, pair order, batch size and precision for all arms. Only `policy_trajectory_mode` changes between `single_step` and `counterfactual_time`; include a zero-action arm. Use two seeds and the previously frozen quality and white-clipping rules. Do not tune thresholds on these evaluation results.

Example pilot setup on the GPU workstation (replace paths with the already frozen split/cache):

```bash
python -m pytest -q
python -m morphoflow_ihc train-joint --cache "$TRAIN_CACHE" --config configs/mist_her2_quality.json --groups 1000 --epochs 50 --batch 1 --seed 1234 --amp fp32 --no-time-limit --output "$RUN/single-step.pt"
python -m morphoflow_ihc train-joint --cache "$TRAIN_CACHE" --config configs/mist_her2_counterfactual_time.json --groups 1000 --epochs 50 --batch 1 --seed 1234 --amp fp32 --no-time-limit --output "$RUN/counterfactual-time.pt"
```

Repeat both policy arms at seed 5678, plus the matched `--zero-action` control. Evaluate the same held-out pairs with `scripts.evaluate_maps` and retain per-image results. Compare the frozen MAPS SSIM, PSNR, FID and Rave thresholds, supplementary DAB global/histogram/multiscale diagnostics, tissue white clipping, and same-checkpoint full-trajectory policy-on/off differences. Report step coverage and wall time. The temporal mode uses four candidate continuations plus one no-op continuation after the shared prefix, so its training sampling is expected to cost more than the single-step mode; measure this on the target GPU.

## Evidence status

CPU tests exercise time conditioning, sampled-step counterfactual rewards, no-op-anchored PPO updates, legacy checkpoint migration, one joint optimizer update and temporal inference. These establish code-path consistency only. GPU training, 1024px inference peak memory, held-out MAPS metrics, source-generalization, clinical membrane localization, and efficacy versus single-step PPO are not established by the CPU checks. Do not use this candidate for formal training until the matched pilot passes the predeclared gates on the target environment.
