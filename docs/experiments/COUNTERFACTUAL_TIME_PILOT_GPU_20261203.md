# Counterfactual flow-time PPO GPU pilot (2026-12-03)

## Result

The new mode completed a matched two-seed pilot on the RTX 5070 Ti and was evaluated on the same frozen 123-pair development cohort for all arms. Counterfactual-time PPO improved Rave over single-step PPO on both seeds, by **+0.0186** and **+0.0227**. It did not pass the frozen screening gates: seed 1234 FID worsened by **5.45** versus single-step (maximum allowed worsening: 2.0), and tissue-white fraction versus the zero-action arm increased by **1.05 pp** and **1.39 pp** (maximum: 1.0 pp).

This is a useful efficacy signal, not a go-ahead for formal training. It does not establish superiority across sources: the 123 pairs span the same 16 reserved source prefixes used by earlier development screening, and the pilot was only 1,000 groups per arm.

## MAPS results

All values are means over 123 native-size 1024×1024 pairs. Policy-on arms use the learned policy; `zero_action` is a matched generator/critic training control without policy updates. FID lower is better. Tissue-white is the share of reference-tissue pixels where any predicted RGB channel equals 255.

| Seed | Arm | SSIM | PSNR | FID | Rave | Rc | Rp | Tissue-white |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1234 | Single-step | 0.00825 | 7.890 | 324.95 | 0.3103 | 0.4554 | 0.1652 | 56.33% |
| 1234 | Counterfactual time | 0.00855 | 7.818 | 330.40 | 0.3289 | 0.4559 | 0.2019 | 56.92% |
| 1234 | Zero-action | 0.00827 | 7.833 | 322.96 | 0.2766 | 0.4564 | 0.0967 | 55.86% |
| 5678 | Single-step | 0.00821 | 7.973 | 323.54 | 0.3191 | 0.4538 | 0.1843 | 56.15% |
| 5678 | Counterfactual time | 0.00831 | 8.017 | 323.00 | 0.3418 | 0.4491 | 0.2344 | 56.51% |
| 5678 | Zero-action | 0.00819 | 7.947 | 330.48 | 0.3032 | 0.4420 | 0.1643 | 55.12% |

Counterfactual-time minus single-step was:

| Seed | Δ SSIM | Δ PSNR | Δ FID | Δ Rave | Δ tissue-white |
|---:|---:|---:|---:|---:|---:|
| 1234 | +0.00030 | −0.072 dB | +5.45 | +0.0186 | +0.59 pp |
| 5678 | +0.00010 | +0.044 dB | −0.54 | +0.0227 | +0.36 pp |

Against zero-action, counterfactual-time Rave increased by +0.0523 and +0.0386, but tissue-white increased by +1.05 pp and +1.39 pp. Absolute tissue-white remained high (56.9% and 56.5%), so the relative clipping guard alone does not solve the generator's white saturation.

## Training cost and execution

- Each seed used fresh, matched initialization, the same 3,424-pair training cache, batch size 1, FP32, and a 50-epoch learning-rate schedule paused at 1,000 groups. The three arms were single-step PPO, counterfactual-time PPO, and zero-action.
- Approximate per-arm wall times from local log timestamps: single-step 9.5–10.3 minutes; counterfactual time 9.0–9.5 minutes; zero-action 5.8–5.9 minutes. On this pilot, the new mode did not show an added wall-time penalty over single-step; the tiny two-seed sample is insufficient to claim it is faster.
- Both sampled-time logs contain observations at all four Euler indices. Training checkpoints reached group 1000. There was no CUDA OOM or nonfinite training output.
- Evaluation used FP32 with TF32 disabled, the same image noise seed (1234) across arms, actual Fiji, and the frozen split SHA-256 `b0ef81524ef92bcde827bc98946d68a96142e2a140a4057664f3a13996f622a3`. Cache index SHA-256: `e4fd43d224a3fd721794bcbfe8349191c730213bdf5a7db24d2a972fb389c1a4`.
- All six arms produced 123 predictions, 123 per-image metric rows, and 123 generated/reference Fiji rows; prediction provenance hashes matched. Fiji returned code 1, but each invocation emitted the completion marker and passed row-count and provenance checks. The nonzero code is retained in the machine-readable record.
- The pilot uses a previously screened development cohort. Results are exploratory and should not be described as a fresh external or source-generalization test.

## Decision

Keep `counterfactual_time` as a research candidate because both seeds improved Rave relative to single-step PPO. Do **not** promote it to formal training yet: seed 1234 failed the FID gate and both seeds failed the tissue-white gate versus zero-action. Before another matched run, address absolute tissue saturation and repeat the frozen comparison with the same two-seed design. The reported MAPS metrics are quantitative; this run did not include a separate blinded visual-quality review.

Machine-readable metrics and provenance are in `COUNTERFACTUAL_TIME_PILOT_GPU_20261203.json`; sanitized group diagnostics are in `COUNTERFACTUAL_TIME_PILOT_GPU_20261203.jsonl`. No images or checkpoints are included.
