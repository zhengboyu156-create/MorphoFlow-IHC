# No-palette spatial-DAB preflight (2026-12-14)

## Result

The **short CUDA engineering preflight passed** for the exact unprojected spatial-DAB profile: four FP32 updates, resume from the step-4 checkpoint for one more update, and native 1024×1024 inference. This checks execution and recovery only. It does not clear full formal training or establish image quality.

No formal training was started. The complete run remains a separate decision after reviewing quality on a fixed development set.

## Configuration and provenance

- Code branch: `fix/palette-projection-risk-20261214`
- Code commit used: `b53fc48588bc17f2cb2742595f1beb337e75154c`
- Config: `configs/mist_her2_spatial_dab.json`
- Config SHA-256: `635438cd2305ebb9fc68098b7e9800be7f0c066d3695ebf64ec7e24e9afa1248`
- Effective config SHA-256: `2c6ac8849934d96fa66721e9219206cfc80cfdbe86aa2dcb3c4773d286a894a1`
- `stain_palette_constraint=false`; flow objective `phase_regional_od_expression`; flow/PPO spatial DAB weights `0.125/0.25`; `flow_region=16`.
- Cache: 4,642 training entries and 1,000 test entries. Training manifest SHA-256: `bba26774d5047b08607e592c7bd01055106174475e1ba7c82d76c67277098ff0`; cache index SHA-256: `6819928e5488259264fbf99ac99169f1204aa1bbbcf81dd7e7c35387c763187e`.
- Runtime: RTX 5070 Ti, FP32, TF32 disabled, batch 1, seed 1234, `--workers 4 --retain-flow-activations 2`.
- Five updates are **5/4,642 = 0.00108 epoch-equivalents**, not a completed epoch.

## Checks and observations

- Four updates completed and saved a checkpoint. Resume loaded step 4 and completed step 5.
- Checkpoint reports `stage=rl`, `step=5`, and `stain_palette_constraint=false`. Model/policy tensors: 254, all finite. Flow, critic and PPO optimizer state tensors: 762, all finite and present.
- No skipped generator/critic updates, nonfinite gradients, gradient-alignment fallbacks, or FP64 clipping recoveries were logged.
- At step 5: Flow loss 0.1263, PatchNCE 2.2869, critic loss 0.5091, generator adversarial loss 1.8448. These are finite smoke-test values, not convergence evidence.
- PPO's mean RGB difference from zero-action was `1.33e-6`; mean DAB alignment confidence was `0.0142`, with no tiles above the high-confidence threshold. This confirms the code path ran, but the policy's visible effect was negligible at this very early point and fine registration evidence was weak.
- Native inference completed at 1024×1024 and saved an RGB PNG.

The earlier first invocation exited before any update because the sparse worktree omitted the tracked manifest. After restoring the exact Git-tracked manifest, the fresh `_run2` execution above completed. No checkpoint from the failed invocation was used.

## Quality and release limits

Turning off fixed H/DAB projection avoids the previously measured projection-induced red-shift path. It does not constrain the residual stain axis and does not prove color fidelity. The 1024 smoke image was not scored or visually treated as a quality result. No SSIM, PSNR, FID, or Fiji Rave was run.

The existing CPU suite remains 159/159 passed; compileall, diff check, and the strict profile validator passed. The brief GPU run does not replace full-epoch stability checks or image-quality comparison. Do not infer the final style, texture, or PPO usefulness from these five updates.

## Local outputs

Run directory: `D:\2222\formal_mist_her2_spatial_dab_nopalette_preflight_20261214_run2`

- Checkpoint SHA-256: `E41E807D14592291CFD612E8B1F20B66685B0FAB7716378FAA5806AAAFABB0C9`
- Smoke PNG SHA-256: `A2C021FE50186BFD4AFED54A83BC5F766B24120F3EDB7C6090CDCA02A5AF83AD`
- Checkpoint and PNG remain local and are intentionally not uploaded.
- The three logs are uploaded here: [initial training](../../artifacts/formal_spatial_dab_nopalette_preflight_20261214/train_initial.log), [checkpoint resume](../../artifacts/formal_spatial_dab_nopalette_preflight_20261214/train_resume.log), [1024 inference](../../artifacts/formal_spatial_dab_nopalette_preflight_20261214/infer.log).

Log SHA-256:
- `train_initial.log`: `C424CF903D053E560420C4D9C21F06B42A765D0F0E57B268887C844F96A13FDD`
- `train_resume.log`: `46F605E98FB60DE86AE6EECC9A30C1F8FAA041F151FE1A858465A577AB616D07`
- `infer.log`: `EFCD9C3E3E7C808C3BE79149AD12F0B065258578166EE3187C582B31D22FBE87`

