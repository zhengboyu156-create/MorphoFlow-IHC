# MorphoFlow-IHC loss curve review, 2026-12-18

## Scope

Parsed the run's `*.stdout.log` records, deduplicated by `groups`, and obtained 466 records spanning group 1 through 232,100. The run corresponds to 50 epochs at 4,642 groups per epoch. Curves show logged points plus a 9-point rolling median. This review describes optimization logs and PPO diagnostics. It does not establish image quality or validation-set efficacy.

## Observations

- **Flow / CFM**: noisy, with isolated spikes (maximum 1.0697). Epoch-binned median is lower late in training: median across epochs 1–5 is 0.0623 versus 0.0320 across epochs 41–50. The late curve is still non-monotonic, with intermittent spikes. This is not by itself evidence of divergence because CFM samples stochastic time/noise and training patches vary.
- **PatchNCE**: initial transient is high, then settles. Epoch-binned median is 0.0672 in epochs 1–5 and 0.0570 in epochs 41–50. No sustained upward trend is apparent.
- **PatchGAN discriminator loss**: fluctuates around roughly 0.68–0.71 in epoch-bin medians, with occasional dips and spikes (overall max 1.3325). Since this is an adversarial game and depends on the exact loss definition, it should be interpreted together with generator adversarial loss and discriminator logits, not as a standalone convergence score.
- **Generator adversarial loss**: its smoothed median rises from 0.7067 (epochs 1–5) to 0.8931 (epochs 41–50), ending around 0.92. That indicates the generator's adversarial objective became harder under the evolving discriminator. It is a warning to inspect images and logits, but does not alone prove collapse or poor output.
- **PPO policy loss**: centered near zero (median −0.00163; range −0.1333 to 0.0643) and visibly noisy. This can occur with clipped PPO updates. The scalar policy loss is not evidence by itself that the policy improves output.
- **PPO KL**: notable excursions. 18/466 logged points exceed 0.05, 5 exceed 0.10, and the maximum is 0.31194 at group 138,000 (about epoch 29.73). Another point reaches 0.23089 at group 136,000. These are clear update-size anomalies worth reviewing. The trace later returns to low KL, so this is not a sustained divergence pattern. If hard KL rollback was disabled for this run, these spikes were not automatically rejected.
- **Reward diagnostic**: mean-action minus zero-action reward is positive on average (mean 0.01522, median 0.00821), but negative at 162/466 points (34.8%). It is therefore mixed across batches. This is a training diagnostic, not an independent validation result or proof of image-quality gain.
- **Alignment confidence**: the logged `dab_alignment_confident_fraction` is zero at every point; median mean-confidence is 0.0130. The high-confidence pixel-correspondence path was therefore never active according to this diagnostic. Other regional/texture objectives may still contribute. This means the run should not be described as having strong pixel-level registration supervision.
- **Numerical/update health**: logs report zero generator/critic skipped updates and zero non-finite-gradient counts. No logged evidence of NaN/Inf or skipped generator/critic steps was found.

## Assessment

The run completed its 50-epoch schedule, and the primary supervised losses generally decreased or stabilized. The main logged concern is PPO KL spikes in the middle of training, alongside reward deltas that are not consistently positive. A second methodological limitation is the near-zero alignment confidence. The adversarial loss trend also merits image-level review, but cannot diagnose quality alone.

Do not compare raw magnitudes across CFM, PatchNCE, discriminator, generator-adversarial, and PPO losses. Their scales and meanings differ. These logs cannot answer whether FID/Rave or HER2 membrane morphology improved. Use the locked evaluation outputs and inspect paired generated/reference images for that conclusion.

## Files

- `loss_curves_and_anomalies.png`: all five losses and two PPO diagnostics.
- `loss_curves_and_anomalies.pdf`: vector export.
- `loss_curve_points.csv`: deduplicated source records used for plotting.
- `summary_stats.json`: machine-readable counts and extrema.
