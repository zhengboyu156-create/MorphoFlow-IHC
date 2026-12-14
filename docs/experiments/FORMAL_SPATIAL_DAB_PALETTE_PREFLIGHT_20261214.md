# Formal spatial-DAB plus palette preflight (2026-12-14)

## Result

The **engineering preflight passed** for the new combined configuration. This is not an image-quality result and does not establish that palette projection improves FID/Rave or membrane detail. No full training was started.

**Retrospective risk note:** a prior direct MIST-HER2 audit measured a mean Lab `a*` shift of +6.24 from this fixed H/DAB projection alone. This configuration still enables that projection. The smoke result must not be read as color-safety evidence; see the [projection risk review](PALETTE_PROJECTION_RISK_20261214.md). The existing `mist_her2_spatial_dab.json` disables the projection while retaining the spatial DAB objective.

The new profile retains the existing spatial-DAB terms and turns on the H/DAB palette projection that was missing from the speed-benchmark profile. The previous profiles remain unchanged for reproducibility.

## Frozen configuration

- Config: `configs/mist_her2_formal_spatial_dab_palette.json`
- Config-file SHA-256: `258b28a90d8416b877d6d7df66f5040961bec1bea57b44a209f5b29c05dc2a76`
- Effective-config SHA-256 in training log: `6a4eb440bccc54f296a655b9ae5810f55b6b1cb75b686f4b8874be0f3b892e5c`
- `stain_palette_constraint=true`; `flow_objective=phase_regional_od_expression`
- `flow_dab_spatial_weight=0.125`; `policy_dab_spatial_weight=0.25`; endpoint mass weight `0`
- The generator remains CFM + PatchNCE + PatchGAN. Palette projection changes the stain-state domain; it adds no loss term.
- The strict profile validator rejects changes to the palette flag, spatial weights, or CFM objective.

## Preflight execution

- Device: NVIDIA GeForce RTX 5070 Ti, CUDA FP32, TF32 disabled by `--maps-protocol`.
- Cache: official MIST-HER2 cache bound to the bundled manifest; startup provenance reports 4,642 train pairs. The official test set was not read for training.
- Four optimizer updates completed with batch 1 and the 50-epoch MAPS schedule selected. This is about `0.00086` epoch-equivalents and is only a short path check.
- `--retain-flow-activations 2` was active. The run used a fresh output directory and did not resume or overwrite another checkpoint.
- Cumulative logs reported 4/4 batches with PPO signal, 8 accepted PPO optimizer passes, and zero skipped critic/generator updates, gradient-alignment fallbacks, FP64 clipping recoveries, or nonfinite gradients.
- All logged losses/reward diagnostics, model tensors, and the three optimizer states were finite. Checkpoint stage/step/config and optimizer presence were verified after reloading it.
- Native 1024x1024 inference completed and produced RGB8 PNG output.

## Observations and limits

- The 4-update PPO diagnostic had `mean_vs_zero_rgb01_mae` below `7e-7`; this shows that PPO's output effect was negligible over this tiny run. It neither proves nor disproves efficacy after full training.
- Mean alignment confidence was `0.0110` on the first logged update and `0.0141` at the final update; the fraction above `0.5` was `0`. Thus the local DAB term was operating mainly in its softened/coarse fallback regime on these crops. The preflight confirms execution, not fine membrane registration.
- The 1024 image comes from a four-update checkpoint and is a pipeline smoke image, not a quality sample for model selection.
- No FID, SSIM, PSNR, direct-Fiji Rave, or comparative visual-quality assessment was run. The palette-plus-spatial-DAB combination remains an unvalidated image-quality candidate.

## Artifacts and reproduction

- Local preflight directory: `D:\2222\formal_mist_her2_spatial_dab_palette_preflight_20261214`
- Checkpoint SHA-256: `a80fee32cb2a70e7bb61d62193b07af6aafc14cbc36c5a242e7d0342998d5217`
- Prediction: `D:\2222\formal_mist_her2_spatial_dab_palette_preflight_20261214\smoke_1024.png`
- The raw JSON training log is archived as [`train.log`](../../artifacts/formal_spatial_dab_palette_preflight_20261214/train.log). Checkpoint and prediction image are intentionally not uploaded.

Reproduction command (replace the output directory with a fresh path):

```powershell
python scripts/validate_formal_spatial_dab_palette_config.py configs/mist_her2_formal_spatial_dab_palette.json
python -m morphoflow_ihc train-joint --maps-protocol --cache D:\2222\formal_mist_her2_ppo1_seed1234\cache --config configs/mist_her2_formal_spatial_dab_palette.json --output D:\2222\formal_mist_her2_spatial_dab_palette_preflight_20261214\preflight.pt --device cuda --epochs 50 --groups 4 --batch 1 --seed 1234 --amp fp32 --no-time-limit --save-every 4 --retain-flow-activations 2
python -m morphoflow_ihc infer --checkpoint D:\2222\formal_mist_her2_spatial_dab_palette_preflight_20261214\preflight.pt --image D:\2222\datasets\MIST_HER2\trainA\100M2004069\100M2004069_10_12.jpg --marker HER2 --output D:\2222\formal_mist_her2_spatial_dab_palette_preflight_20261214\smoke_1024.png --device cuda --seed 1234
```
