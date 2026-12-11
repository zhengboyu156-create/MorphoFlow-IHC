# Flow Matching step 94,000 interim MAPS evaluation

## Checkpoint

The request was for epoch 20, but the exact epoch-20 boundary (step 92,840) was not retained. Training saves a rolling checkpoint every 1,000 updates and only formal.pt remained. This evaluation therefore used step 94,000, equal to 20.25 epoch equivalents; the training log labels it epoch 21. Do not describe it as an exact epoch-20 checkpoint.

The checkpoint was copied to an immutable snapshot before evaluation. SHA-256: 72b155abb5644f94f4072b6fd6ec3aeb3f678d0a62cf1bc7aeac821afd82bae5.

## Protocol and metrics

Evaluated all 1,000 pairs from the MIST-HER2 official test split at native 1024×1024 resolution, using the same MAPS-MIST-HER2 evaluator, FP32 with TF32 disabled, seed 1234, deterministic per-pair SHA-256 noise, and direct Fiji Rave.

| Metric | MAPS epoch 10 | Flow step 69,000 (14.86 epochs) | Flow step 94,000 (20.25 epochs) |
|---|---:|---:|---:|
| SSIM ↑ | 0.1760 | 0.2180 | 0.1926 |
| PSNR ↑ | 13.6126 | 14.4250 | 14.0738 |
| FID ↓ | 72.8922 | 104.7800 | 69.5139 |
| Fiji Rave ↑ | 0.6311 | 0.6084 | 0.6694 |

Compared with MAPS epoch 10, all four metrics are better at step 94,000: SSIM +0.0165, PSNR +0.4611 dB, FID −3.3784, and Rave +0.0383. Compared with Flow step 69,000, FID and Rave improve, while SSIM and PSNR decrease.

Rave components are Rc 0.8544 and Rp 0.4843. Relative to MAPS epoch 10, Rc is lower (0.8869) while Rp is higher (0.3753); the combined Rave is higher.

## Quality findings and execution checks

- The main image-quality concern remains low DAB expression. Signed global DAB error is −0.1631, defined as generated minus reference; absolute error is 0.1964. A sampled pair also looks paler than its reference. These are aggregate/visual diagnostics, not cell-level membrane measurements.
- Tissue white fraction is 0.00478 (0.478%). The pale output is not explained by widespread white saturation.
- Prediction PNGs, per-image metrics, reference Fiji measurements, and generated Fiji measurements each cover 1,000 unique, matching names. Both Fiji CSVs have 1,000 completion markers; all measurements are 1024×1024, 8-bit, area 1,048,576.
- Fiji reference exited 0. Fiji generated exited 1 despite its complete CSV and valid integrity checks. The evaluator itself exited 0. The Fiji return code remains an execution anomaly, but no measurements were missing.
- This official test split has already been used for interim checkpoint monitoring, so this result is diagnostic rather than a new blind final test.

The checkpoint weights and prediction PNGs are not included in this Git archive. It contains metrics, Fiji measurements, runtime logs, config, and provenance.

## Local output

Prediction directory: D:\2222\morphoflow_step94000_20p25epoch_maps_eval_20261211\results\predictions

The saved predictions and all evaluation files are under the results directory. Example pair: 100M2004069_10_9.png.