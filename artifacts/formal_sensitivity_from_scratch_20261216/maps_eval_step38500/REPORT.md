# MAPS metrics: fresh sensitivity checkpoint at step 38,500

## Result

This is an intermediate diagnostic of the fresh-from-random-initialization run, not the completed 50-epoch result. The checkpoint was saved after step 38,500 (epoch 9 in the trainer log) and its SHA-256 is `630EA01359055B21DE99715CFF69FCB88202E427081B63A197E930E6754614C0`.

Evaluation used 1,000 MIST-HER2 official test pairs at native 1024 x 1024 resolution, seed 1234, per-pair deterministic noise, FP32 with TF32 disabled, and the policy enabled. The same official cohort was used for previous checkpoint monitoring, so this is descriptive monitoring, not an independent final test.

| Metric | Step 38,500 |
|---|---:|
| SSIM (higher is better) | 0.189978 |
| PSNR dB (higher is better) | 12.177558 |
| FID (lower is better) | 163.421323 |
| Fiji Rave (higher is better) | 0.526743 |
| Fiji Rc | 0.794443 |
| Fiji Rp | 0.259044 |

Additional DAB distribution, multiscale regional, and tissue white-fraction diagnostics are in `summary.json`.

The immediately preceding diagnostic checkpoint (step 87,501) had SSIM 0.182482, PSNR 13.798832, FID 119.450638, and Rave 0.616703. This is not a controlled comparison: it was a later checkpoint from a resumed training history, while step 38,500 is from the new random initialization; training durations and model histories differ.

## Coverage and integrity

- Prediction files: 1,000; per-image metric rows and unique pair IDs: 1,000.
- Direct Fiji reference/generated tables: 1,000 unique image stems each; both completion markers report `1000`; image stems match the per-image metric cohort.
- Fiji process return codes were 1 for both tables, but the evaluator validated complete tables and wrote the final summary. This execution anomaly is retained in the logs and summary.
- Official manifest SHA-256: `BD667A845DDF15071815C6F31A042D190ABC353ECF2C14F5CFC5F6D8C6695571`.
- Evaluation used `scripts/evaluate_maps.py`; full provenance and source-code hashes are in `summary.json` and `prediction_provenance.json`.
- Training was paused at the saved step 38,500 checkpoint to free GPU memory, then resumed from the byte-identical snapshot. It is currently running again.
- Checkpoint weights and prediction images are kept locally, not in Git. This Git archive contains metrics, provenance, Fiji tables, and logs only.

Local predictions: `D:\2222\morphoflow_fresh_step38500_maps_eval_20261216\results_retry\predictions`.
