# MAPS metric diagnostic — sensitivity estimator checkpoint step 87,501

This is an intermediate checkpoint diagnostic, not the completed 50-epoch result. The final MAPS checkpoint gate was not used because step 87,501 is not epoch 50. Evaluation used all 1,000 official MIST-HER2 test pairs at native 1024×1024 resolution, FP32 with TF32 disabled, policy enabled, seed 1234, and per-pair deterministic noise.

## Results

| Metric | Step 87,501 | Step 70,500 | Difference |
|---|---:|---:|---:|
| SSIM ↑ | 0.18248 | 0.21087 | −0.02838 |
| PSNR ↑ | 13.7988 | 14.5795 | −0.7807 dB |
| FID ↓ | 119.4506 | 90.2793 | +29.1714 (worse) |
| Fiji Rave ↑ | 0.61670 | 0.61485 | +0.00186 |

Step 87,501 Rave components: Rc 0.93105, Rp 0.30236. Reference-tissue white-saturation fraction: 0.00016494 (0.01649%).

These values are mixed, with SSIM, PSNR and FID worse while Rave rose slightly. Step 70,500 predates the estimator transition at step 72,000. In addition, inference module hashes differ between those runs, so this comparison is descriptive and does not isolate the PPO estimator. Both evaluations reused the official test split for checkpoint monitoring; they are not independent final validation.

## Coverage and execution

- Predictions: 1,000 PNGs; per-image metric rows: 1,000.
- Direct Fiji reference and generated tables: 1,000 unique names each; both `.done` markers equal `1000`.
- Fiji returned code 1 for each batch despite complete, validated tables. The evaluator records this anomaly.
- Checkpoint step 87,501 SHA-256: `61df8837d4267491a9ea557962fefe4c0cc9c597d5185ef94d8dd6d036bda87e`.
- Sensitivity training effective config SHA-256: `2a2395810da6fc657af0eb6defe7910891ebc5a17444536aff642fce74526d9c`.

The local 1,000 predictions remain at `D:\2222\morphoflow_latest_step87501_maps_eval_20261216\results\predictions`. Git contains metrics, provenance, Fiji tables and logs only; no checkpoint or prediction images.
