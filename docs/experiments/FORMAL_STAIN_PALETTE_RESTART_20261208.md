# Formal stain-palette restart (2026-12-08)

## Root cause and retained old run

The epoch-10.77 evaluation showed a pale yellow/gray-cyan cast and diffuse DAB. The saved checkpoint itself confirms this was the configuration actually trained: `phase_regional`, `stain_inward_gradient=true`, `stain_source_noise=null`, `stain_palette_constraint=false`, `align_auxiliary_gradients=false`, all-channel PPO, and `flow_dab_mass_weight=0`. The launch manifest used code commit `d58dac693687bee44f4f3f9b5e5af1d5db2caa2` and the old `mist_her2_formal_ppo1.json`; the palette-aware candidate was not active.

The old process was explicitly stopped for this requested restart after saving its latest checkpoint, step 67,000 (about 14.43 epoch equivalents). The checkpoint, exact old config, command/manifest, and training logs are retained locally at `D:\2222\formal_morphology_anchored_flow_fp32_seed1234_20261208\superseded_run_archive_before_palette_restart_20261208`. Old checkpoint SHA-256: `a9e3efe22d68b3242c69d8dc0f340b9c8860b2a5d076fe4f8af6262251dbaea3`. The restarted run must start from initialization; it must not resume these weights or optimizers.

## Corrected profile

Use [`mist_her2_formal_ppo1_stain_palette.json`](../../configs/mist_her2_formal_ppo1_stain_palette.json). It freezes these changes for the formal run:

- H&E-anchored stain-space source with `stain_source_noise=0.05`, plus the H/DAB nonnegative palette projection at the source, flow target, critic reference, and rendered state. This removes the unconstrained residual color direction that the old all-channel run could use.
- `phase_regional_od_detail` CFM: keeps 16 px phase-regional velocity supervision and adds within-region OD detail inside the existing CFM term. It does not add a fourth generator loss.
- `align_auxiliary_gradients=true` and critic label smoothing 0.1 to control PatchNCE/PatchGAN gradient conflict and discriminator saturation found in the earlier pilot. Gradient alignment adds backward compute; measure epoch throughput after startup.
- DAB-only, full-path counterfactual PPO with regional-mass reward. This restricts direct PPO control to the DAB coefficient while preserving the three-channel checkpoint head shape.
- Generator losses remain CFM + PatchNCE (weight 1) + PatchGAN (weight 1). `flow_dab_mass_weight=0.0` remains explicit. The 0.5 endpoint-mass pilot increased Rave and Rp but missed FID, strong/weak DAB-order, and tissue-white guardrails; it is not carried into this run.

The palette configuration is supported by the prior matched 11-pair pilot, where it reduced out-of-palette color and high-frequency artifacts. That pilot did **not** establish correct DAB intensity ordering or full-data efficacy. No configuration can be claimed to have fixed image quality before the restarted model is evaluated.

## Configuration guard and log provenance

Run `python scripts/validate_formal_stain_config.py configs/mist_her2_formal_ppo1_stain_palette.json` before either preflight or formal launch. The validator requires the palette, H&E source, OD-detail, gradient-alignment, DAB-only policy, and zero endpoint-mass settings to be explicitly present; it rejects the old all-channel profile. `train-joint` startup logs now include the fully resolved configuration and its canonical SHA-256. The checkpoint also embeds its effective config.

Fixed schedule: 4,642 official training pairs, 512 px crops, batch 1, FP32, seed 1234, 50 epochs, 10 decay epochs, no time cap, and save interval 1,000. The new output root is `D:\2222\formal_morphology_stainpalette_dabppo_fp32_seed1234_20261208`; it is separate from the archived run. The existing training cache remains at `D:\2222\formal_mist_her2_ppo1_seed1234\cache`.

## Preflight and launch commands

The 4-update CUDA preflight must use a separate output and the same frozen cache/config. It checks the MAPS training-cache gate, FP32 update, checkpoint config, and native 1024 px inference. It is an engineering check only; it does not prove final image quality.

```powershell
python scripts/validate_formal_stain_config.py configs/mist_her2_formal_ppo1_stain_palette.json
python -m morphoflow_ihc train-joint --maps-protocol --cache D:\2222\formal_mist_her2_ppo1_seed1234\cache --config configs/mist_her2_formal_ppo1_stain_palette.json --output D:\2222\formal_morphology_stainpalette_dabppo_preflight_20261208\preflight.pt --device cuda --epochs 50 --groups 4 --batch 1 --seed 1234 --amp fp32 --no-time-limit --save-every 4
python -m morphoflow_ihc infer --checkpoint D:\2222\formal_morphology_stainpalette_dabppo_preflight_20261208\preflight.pt --image D:\2222\datasets\MIST_HER2\trainA\100M2004069\100M2004069_10_12.jpg --marker HER2 --output D:\2222\formal_morphology_stainpalette_dabppo_preflight_20261208\smoke.png --device cuda --seed 1234
```

Only after the preflight and its checkpoint/config/hash checks pass, launch from scratch:

```powershell
python -m morphoflow_ihc train-joint --maps-protocol --cache D:\2222\formal_mist_her2_ppo1_seed1234\cache --config configs/mist_her2_formal_ppo1_stain_palette.json --output D:\2222\formal_morphology_stainpalette_dabppo_fp32_seed1234_20261208\formal.pt --device cuda --epochs 50 --batch 1 --seed 1234 --amp fp32 --no-time-limit --save-every 1000
```

The official 1,000-pair MAPS evaluation remains a final checkpoint comparison, not a preflight/tuning loop. Report SSIM, PSNR, FID, direct-Fiji Rave (`Rc`, `Rp`), tissue-white fraction, regional DAB amount, and paired visual examples. In particular, inspect whether strong-reference quartiles produce stronger generated Fiji IntDen; this was not fixed in the prior short pilot.

## Current state

Code commit `aa5909d13954752780c10a4dd889f68112038d1e` passed all 105 repository tests, compileall and `git diff --check`. The config guard accepted this palette profile and rejected the old all-channel formal config. A four-update FP32/CUDA smoke completed on the 4,642-pair cache with finite losses, wrote a checkpoint whose embedded config matches the locked profile, and passed native 1024×1024 RGB inference. Details and hashes are in [`formal_stain_palette_preflight_20261208`](../../artifacts/formal_stain_palette_preflight_20261208/RESULTS.md). This establishes the engineering path only, not image-quality efficacy.

The corrected 50-epoch run initially started from scratch on 2026-12-08 17:06:46 +08:00. It reached update 10,000 (two full epochs plus 15.4% of epoch 3), then exited at 19:38:42 with `RuntimeError: The total norm ... for gradients ... is non-finite` from generator gradient clipping in `flow_update`. The last logged scalar losses were finite; the old error did not identify whether a tensor contained NaN/Inf or the FP32 aggregate norm overflowed. The update index of the failing batch was not logged. The step-10,000 checkpoint and all three optimizer states are finite and preserved.

Replaying that checkpoint through update 11,000 with the old code did not reproduce the failure. Commit `bfdacfcc85aa5fbe1ebb488ae6568555b938c88a` therefore adds finite-safe FP64 global gradient alignment and an FP64 clipping fallback when gradients are finite but their FP32 norm overflows. If an actual nonfinite gradient remains, that optimizer update is skipped and logged; a safe checkpoint is written, and three consecutive skipped batches stop training. The loss terms, coefficients, model configuration, and 50-epoch schedule are unchanged. The full suite now reports **108 passed**, compileall and `git diff --check` pass, and a one-update resume smoke from step 11,000 to 11,001 completed with finite losses and no safety fallback.

Training resumed under the guarded code from the verified step-11,001 checkpoint at 22:13 +08:00. At 22:31 +08:00 the process was active with a verified step-12,001 checkpoint: two full epochs are complete, and epoch 3 is about 58.5% complete. The effective configuration hash still matches; all model tensors are finite, all three optimizer states are present, stderr is empty, and cumulative nonfinite-gradient skips/fallbacks/recoveries remain zero. The latest batch losses are finite. PPO's reward difference has changed sign across logged points, so these training rewards are not evidence of image-quality improvement. Checkpointing is every 500 updates. No full image-quality evaluation has run. Failure logs, checkpoint hashes, replay and resume diagnostics are archived in [`formal_stain_palette_run_20261208`](../../artifacts/formal_stain_palette_run_20261208/README.md).
