# Regionally tolerant conditional RGB flow

Each training sample is a filename-level H&E/IHC pair. Both crops use the same canonical coordinate. The loader rejects missing pair members, mismatched groups/splits, and unequal canonical image dimensions. Pair identity does not imply pixel-perfect registration, so the flow objective is regionally pooled and the realism critic does not receive H&E.

## Generator: three objectives

The generator is trained with

\[
\mathcal L_G=\mathcal L_{\mathrm{CFM}}+\lambda_{\mathrm{NCE}}\mathcal L_{\mathrm{PatchNCE}}+\lambda_{\mathrm{adv}}\mathcal L_{\mathrm{adv}}.
\]

- **Conditional flow matching** uses paired IHC as endpoint and H&E plus marker as conditions. The implementation calls TorchCFM's `ConditionalFlowMatcher` and uses its guided-diffusion U-Net. It minimizes a four-phase regional velocity error,
  \[
  \mathcal L_{\mathrm{CFM}}^{\mathrm{reg}}=\frac{1}{4}\sum_{p\in\{(0,0),(0,r/2),(r/2,0),(r/2,r/2)\}}\left\|\operatorname{AvgPool}_{r,p}(v_\theta)-\operatorname{AvgPool}_{r,p}(u)\right\|_2^2,
  \]
  with `r=flow_region` (64 px by default). This supervises regional expression instead of exact pixel values. Phase averaging reduces grid-origin effects but does not correct large tissue displacement.
- **PatchNCE** follows the official CUT organization: sample shared spatial indices, project local features, treat same-position H&E/generated-IHC features as positives, and other positions within the image as negatives. It compares the input H&E with its own generated output; it does not use reference-IHC pixel alignment. The exact CUT modules remain available as a pinned submodule for side-by-side comparison.
- **Adversarial loss** uses a marker-conditioned IHC-only PatchGAN with logistic loss. It matches stain appearance without using local H&E/IHC registration as a realism cue.

No separate teacher-distillation or generator reward term is included. The configured MIST weights start at `nce_weight=0.1` and `adversarial_weight=0.1`; they require empirical tuning and are not claimed optimal.

For both Flow-only and joint Flow/policy updates, the auxiliary PatchNCE and PatchGAN terms use the configured noise-to-image Euler rollout from `sample_rgb`. This matches inference and avoids using the conditional bridge state—which contains a mixture of source noise and paired target IHC—as a surrogate generated image. The rollout remains differentiable, so the three generator losses update the velocity network through the full trajectory. This correction changes the training objective and compute cost; checkpoints trained with the earlier one-step shortcut are not equivalent and need a fresh run.

## Morphology features

Both images are projected into a canonical hematoxylin concentration by cancelling the domain's other stain vector: eosin for H&E and DAB for IHC. A residual CNN/FPN processes H concentration, Sobel magnitude and Laplacian channels. Its three returned weights are fixed soft proxies computed from H concentration and edge strength; they are not biological compartments or segmentation masks. DAB is not an input to this encoder.

## PPO policy

Two policy trajectory modes are available. The default `single_step` preserves the original pilot: one bounded regional velocity correction is applied at `action_step`. Its reward compares generated and paired-reference DAB support and amount over overlapping coarse windows (`reward_region`, 128 px by default), rather than requiring cell-wise coordinate matches. PPO samples four candidate actions sharing the same prefix.

The research candidate `counterfactual_time` makes the policy observe normalized flow time and applies its mean correction at every Euler step at inference. During PPO collection, it samples a time index uniformly. The rollout first follows the current policy mean up to that index, samples candidate actions there, and follows the same current-mean policy for the remaining steps. A paired no-op rollout replaces only the selected action with zero while retaining the same H&E, noise, prefix, and suffix policy. Thus the terminal reward difference estimates the selected action's marginal effect in its trajectory context. The no-op return joins the candidate group when computing PPO advantages, so actions are evaluated against a no-correction reference as well as against one another. No reward is assigned to noisy intermediate states.

The more compute-intensive `full_path_counterfactual` candidate instead samples one stochastic full policy path and evaluates every Euler action using a leave-one-step-out terminal counterfactual. For action index `k`, the baseline shares the full path's prefix, replaces action `k` with zero, and recomputes the suffix. At every later step it reuses the original path's Gaussian exploration noise while reevaluating the policy on the counterfactual state. The PPO advantage is `R(full path) - R(path with action k removed)`. No action is removed by a feasibility gate: near-tied rewards receive a continuous confidence weight, and fine-scale support/tissue-white regressions receive a continuous quality weight with a positive floor. Each finite batch runs the PPO optimizer; KL is reported but does not roll the update back. If a full path and its leave-one-step-out counterfactual have identical returns, that action's learning signal is zero because the data contain no preference. This is a research hypothesis, not a novelty claim or a validated improvement.

The `dab_only` policy-control option narrows the PPO action distribution to one scalar field on the DAB coefficient of the stain basis. If the state is `c=(c_H,c_D,c_R)` and the stain decoder uses fixed basis `B=[b_H,b_D,b_R]`, then the direct policy increment is `Δc=(0,u,0)` and its linear optical-density increment is exactly `BΔc=b_Du`. This is a parameterization property, not evidence that the basis perfectly separates biochemistry. Later Flow velocities depend on the altered state, and RGB decoding/clipping can still change the final appearance outside the DAB direction. The policy head keeps its three-output shape for parameter compatibility, but rollout sampling and PPO likelihoods use only channel 1. This adds no U-Net evaluations. The formal-weights single-factor candidate is `configs/mist_her2_formal_ppo1_dab_axis_pilot.json`; it differs from `mist_her2_formal_ppo1.json` only in `policy_control_space`. Changing this field changes the training objective, so the existing exact-config resume guard remains in force.

Before training this candidate, `scripts/diagnose_policy_step_interactions.py` evaluates all `2^K` policy-on/off masks with fixed H&E and initial noise for each selected pair. Its full-path interaction residual is the observed all-on reward minus the all-off reward and the sum of each singleton step's effect. A nonzero residual is evidence of trajectory interactions under this reward and checkpoint; it does not establish that leave-one-out PPO improves image quality. Source-disjoint, multi-seed GPU efficacy tests remain necessary.

The current training configs disable the per-step stain-gamut projection. They retain a total-trajectory correction budget and bounded PPO actions, which constrain action scale without rejecting a sampled trajectory or optimizer pass. The `full_path_counterfactual` config uses soft quality weights based on changes in fine-scale DAB support and tissue-white fraction relative to each ablation. Those diagnostics affect sample weight continuously; they do not replace the paired-IHC terminal reward and add no generator loss. This avoids binary action eligibility, but it does not guarantee that whole-image white clipping or FID improves. Policy-on/off clipping and image metrics must still be measured.

This is an experimental credit-assignment mechanism, not a demonstrated quality improvement. It reuses MorphoFlow's current regional DAB support/amount reward; it does not use StainNFT's staged post-training, curriculum-gated IoU/OD reward, multiscale OD reward as a training objective, or UNI2 reward. The MAPS v1 protocol intentionally rejects this candidate until a separate matched pilot is completed. Candidate collection requires extra full suffix rollouts and is expected to cost more than `single_step`; actual wall time and memory must be measured on the target GPU. Both modes keep the same three generator terms, one discriminator objective, and one PPO objective. The PPO reward remains derived from paired IHC and is not independent biological supervision.

For either mode, the score is not added as a generator loss. On each subsequent generator update, the current policy mean guides the rollout used by PatchNCE and the adversarial loss. Policy parameters are held fixed during this generator step, while gradients pass through the corrected trajectory into the flow network. CFM continues to regularize the base velocity field.

## Data split and limitations

The MIST authors specify 4,642 HER2 training pairs and 1,000 test pairs, with no separate validation set; the bundled archive calls the official test folders `valA/valB`. The loader preserves all 4,642 training pairs and all 1,000 test pairs. Source prefixes are not used as patient identifiers. The test cohort is reserved for final evaluation after training choices are fixed. The regional CFM and PPO reward reduce sensitivity to small shifts. Large/nonrigid mismatch still weakens supervision and cannot be repaired by these losses. The method supervises regional expression, not cell identity or exact positivity location. PatchNCE encourages morphology preservation but does not establish expression status. The model learns paired regional statistics; it does not establish causal cell-level expression understanding.
