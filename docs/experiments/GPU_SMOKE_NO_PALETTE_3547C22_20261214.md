# Current-code CUDA engineering smoke (2026-12-14)

## Result

The latest training/configuration path passed a short CUDA smoke on an RTX 5070 Ti: one FP32 update, checkpoint resume from step 1 to step 2, checkpoint state audit, and native 1024×1024 inference. This is an engineering-path check only, not image-quality evidence. The six-arm efficacy screen is tracked separately and remains in progress.

## Frozen settings

- Source branch commit at launch: `e3aa4dc` (model/training code matches `3547c22`; later commit only added the frozen exploratory pair list and audit).
- Config: `configs/mist_her2_spatial_dab.json`; SHA-256 `635438cd2305ebb9fc68098b7e9800be7f0c066d3695ebf64ec7e24e9afa1248`.
- Effective config SHA-256: `2c6ac8849934d96fa66721e9219206cfc80cfdbe86aa2dcb3c4773d286a894a1`.
- Cache index SHA-256: `6819928e5488259264fbf99ac99169f1204aa1bbbcf81dd7e7c35387c763187e`; 4,642 training pairs.
- FP32, TF32 disabled, batch 1, seed 1234, workers 4, retain-flow-activations 2.

## Checks

- Training reached step 1, checkpoint loaded, then resumed and reached step 2.
- Step-2 checkpoint: 762 optimizer-state tensors present and all finite; `stain_palette_constraint=false`.
- No skipped generator/critic updates, nonfinite gradients, alignment fallbacks, or FP64 clipping recoveries in the two updates.
- Native inference returned a 1024×1024 RGB PNG; Pillow verified format and dimensions.
- Full CPU suite: 169 passed. Related modules compiled, batch diagnostic `--help`, strict config validator, and `git diff --check` passed.

## Local outputs

Run directory: `D:\2222\formal_mist_her2_spatial_dab_nopalette_gpu_smoke_3547c22`

- Checkpoint SHA-256: `0DCC50C8C1FBF689B9555CFEB24BC6DF4A7C43BB6B00AE9F139F49CA536A5C2A`
- Smoke PNG SHA-256: `DD2C6F8233F9E93ED5258A9436AB27641A3F12942EF93FE2B61076C2CD304A7D`
- Checkpoint and PNG remain local; only text logs are uploaded.
- [Training log](../../artifacts/gpu_smoke_3547c22/train.log) · [Resume log](../../artifacts/gpu_smoke_3547c22/resume.log) · [Inference record](../../artifacts/gpu_smoke_3547c22/infer.log)

