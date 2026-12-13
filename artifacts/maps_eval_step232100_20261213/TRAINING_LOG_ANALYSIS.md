# Step 232100 training log and image-artifact analysis

## Provenance

- Training code commit: `194f05f0d9dab91045bced99485c4376d48e2551` on `fix/flow-dab-weight-0125-20261209`.
- Training configuration SHA-256: `e7aa526ecc3ae108ae8424613ba1801adfe8240d71c4a2a4494b2e8f4c21b9c9`; the archived `training_config.json` matches the launch manifest.
- Run: MIST-HER2 official training cohort, 4,642 pairs, seed 1234, batch 1, FP32, 50 epochs. Initial log covers step 0 through 126,000; resume metadata records the same step and configuration; the resumed stream reaches step 232,100 with `stop_reason=target_reached`.
- Final checkpoint SHA-256: `96c7a8ad6467cd0cf26343c6dd8c59f79008b9fba484235637a5375f253b77cc`, matching the checkpoint recorded in the MAPS evaluation summary.
- No checkpoint weights or prediction PNGs are included in this archive.

## Training-log observations

`training_epoch_summary.csv` is derived from logged snapshots, not every optimizer update. The first 40 and final 10 epochs show:

| Logged value | Epochs 1–40 | Epochs 41–50 |
|---|---:|---:|
| `flow_loss` | 0.1023 | 0.0781 |
| Raw local DAB error | 0.5444 | 0.5489 |
| `nce_loss` | 0.1285 | 0.0682 |
| Critic loss | 0.6584 | 0.6387 |
| Generator adversarial loss | 0.7857 | 0.8309 |
| PPO action reward minus zero-action reward | 0.02173 | 0.00968 |
| Positive logged PPO comparisons | 65.1% | 62.5% |
| DAB alignment confidence | 0.004621 | 0.004642 |
| Fraction with confidence at least 0.5 | 0 | 0 |
| Probability mass at alignment search boundary | 0.6493 | 0.6483 |

The final-10-epoch learning-rate factor decays from 0.909 to 0.091. Logged snapshots contain no skipped generator/critic updates or nonfinite-gradient entries. The critic and adversarial losses remain finite and moderate; this rules out an obvious numerical collapse, but the log does not include real/fake logits or per-loss gradient norms, so it cannot establish PatchGAN efficacy.

With `flow_dab_spatial_weight=0.125`, the final-10-epoch mean local-DAB contribution is approximately `0.5489 × 0.125 = 0.0686` of `flow_loss=0.0781`. The remaining approximate CFM scalar is 0.0095. This is a scalar decomposition only; it is not a measurement of gradient share. `flow_dab_mass_weight=0` disables an additional endpoint DAB-mass term; the base stain-state CFM target remains active.

## Image-quality signals and likely mechanisms

1. **Weak DAB is present in the full evaluation.** The per-image metric is prediction DAB mean minus reference DAB mean over reference-tissue pixels. Its mean is `−0.09407`; 592 of 1,000 pairs are below zero. This indicates an overall under-staining tendency, with substantial per-image variation.
2. **Pixel correspondence is poorly supported by training diagnostics.** Over epochs 41–50, mean local alignment confidence is 0.004642, no logged sample reaches the 0.5 confidence threshold, and mean boundary mass is 0.6483. The auxiliary spatial-DAB loss uses confidence to downweight precise pixel matching and falls back to 16 px local means and texture standard deviation in uncertain regions.
3. **The primary CFM target still has a full-strength pixel term.** The configured `phase_regional_od_unit_sum` adds regional OD velocity MSE and pixel OD velocity MSE with unit coefficients. This CFM term is not masked by the alignment confidence. The combination can ask the model to match individual pixels in uncertain serial-section pairs while the auxiliary spatial-DAB loss declines to trust those same pixels. This is a plausible source of softened or fragmented membrane edges.
4. **The policy reward is coarser than a membrane boundary.** PPO compares regional DAB mass at 128 px windows and adds a 16 px local-statistics term; policy actions are predicted on a 32 px grid and bilinearly upsampled. PatchNCE and the IHC-only PatchGAN provide morphology-feature and local texture signals, not membrane-continuity supervision. These objectives can reward area amount or plausible patch texture without specifying a continuous cell membrane.
5. **Hue is not constrained to the H/DAB palette.** `stain_palette_constraint=false` and `policy_stain_gamut_guard=false`. `stain_inward_gradient=true` changes gradients at the optical-density clamp; it does not impose a stain palette. This permits cool or residual-axis color shifts.
6. **The horizontal-stripe check is exploratory.** Evaluation uses full 1024 px images without tile stitching, so the observed pattern is not a tile-overlap seam. `row_spectrum_diagnostic.py` sampled 128 pairs with seed 20261213 and compared row-mean luminance profiles using an H&E-derived tissue mask. Prediction minus H&E normalized power in the 7–9 px period band averaged `+0.00912` (bootstrap 95% interval 0.00452–0.01441); the 24–40 px band averaged `−0.01710` (−0.02713 to −0.00726). The 7–9 px signal is compatible with the U-Net/PatchGAN stride-8 lattice and CFM phase stride, while the 32 px policy grid is not elevated in this check. This brightness-frequency diagnostic is not a validated pathology metric and cannot identify the causal module by itself.
7. **Train/evaluation context differs.** Training uses 512 px crops and evaluation uses full 1024 px images. The U-Net uses GroupNorm, whose per-image spatial statistics depend on the current input field. This is a possible source of color/contrast shift; it has not been isolated in a matched-size experiment.

## Interpretation limits

The logs show stable numerical execution, not that each module improves image quality. The listed mechanisms are evidence-based explanations and hypotheses; confirming the stripe source requires same-image comparisons with PPO disabled and saved intermediate Euler outputs. Fine membrane localization should not be inferred from these regional metrics. The official test cohort has been inspected at several checkpoints, so its results serve as diagnostics rather than a blind final estimate.
