# MAPS metrics for intermediate checkpoint step 70,500

Evaluation date: 2026-12-15 (local time). The checkpoint is an intermediate diagnostic, not the completed 50-epoch MAPS result.

## Protocol and provenance

- Cohort: MAPS/MIST-HER2 official test, 1,000 paired images at native 1024×1024.
- Inference: FP32, TF32 disabled, seed 1234 with deterministic per-pair noise; policy enabled.
- Checkpoint: `formal.pt` snapshot at step 70,500 (15.18 epoch-equivalents), SHA-256 `43df6cff824e51de213577b94dc371ce759c6d87a64470cd62a32bf311eec039`.
- Training config SHA-256: `2c6ac8849934d96fa66721e9219206cfc80cfdbe86aa2dcb3c4773d286a894a1`; cache index SHA-256: `6819928e5488259264fbf99ac99169f1204aa1bbbcf81dd7e7c35387c763187e`.
- The formal `--maps-protocol` evaluation command correctly rejected this checkpoint because it is not at epoch 50. The reported numbers came from the same 1,000-pair MAPS metric implementation without that final-checkpoint gate; they are intermediate monitoring results.

## Metrics

| Metric | Step 70,500 | Step 48,500 | Change | Direction |
|---|---:|---:|---:|---|
| SSIM | 0.21087 | 0.18399 | +0.02687 | improved |
| PSNR | 14.5795 | 13.6339 | +0.9456 dB | improved |
| FID | 90.2793 | 87.0694 | +3.2098 | worse |
| Rave | 0.61485 | 0.59125 | +0.02360 | improved |

Rave components: Rc 0.91792; Rp 0.31177. Reference-tissue white saturation fraction: 0.0001312 across 1,000 evaluable pairs.

This is a mixed metric result: SSIM, PSNR, and Rave rose, while FID worsened. It does not support saying every aspect of image quality improved. Both checkpoints use the same 1,000-pair official test set, and this set has been used for earlier checkpoint monitoring, so the comparison is descriptive rather than an independent final test.

## Integrity and Fiji status

- Prediction PNGs: 1,000; per-image metric rows: 1,000.
- Direct Fiji reference rows: 1,000 unique filenames; generated rows: 1,000 unique filenames.
- Both Fiji `.done` markers equal `1000`; dimensions and bit depth were validated by the evaluation script.
- Fiji launcher returned code 1 for both batches despite complete, validated output tables. The evaluator recorded this status; the nonzero return code is an execution anomaly, while row coverage and done markers passed.

## Files

Full prediction images remain local at `D:\2222\morphoflow_latest_step70500_maps_eval_20261215\results_step70500\predictions` (1,000 PNGs). The Git artifact folder contains summary metrics, per-image metrics, provenance, Fiji tables/markers, and logs; it excludes prediction images and model weights.

After evaluation the formal training process was resumed from the same step 70,500 snapshot with the same config, cache, seed, precision, batch, workers, and activation-retention settings.
