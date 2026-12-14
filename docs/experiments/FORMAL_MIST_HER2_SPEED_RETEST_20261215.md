# Formal MIST-HER2 speed retest (2026-12-15)

## Results

The current training was benchmarked on the same RTX 5070 Ti using the current source commit (033bcf8), the exact formal config and MIST cache, FP32, TF32 off, seed 1234, batch 1, and MAPS schedule. Each arm used 2 warmups, 8 timed updates, and one final save/diagnostic update; the harness ran an unchanged-code baseline repeat to estimate GPU run-to-run variation.

| Retained U-Net activation calls | Candidate seconds/update | Peak allocated | Peak reserved | Relative to retention 2 |
|---:|---:|---:|---:|---:|
| 2 | 0.87835 | 8.56 GiB | 9.06 GiB | baseline |
| 3 | 0.83438 | 11.05 GiB | 11.61 GiB | 5.0% faster |

The two candidate measurements correspond to 56.6 and 53.8 hours for 232,100 updates, before checkpoint/save overhead. Switching from 2 to 3 is projected to save about 2.8 hours. The live retention-2 run independently measured about 0.893 seconds/update through step 2,000, close to the short benchmark. A full epoch has not yet been timed under retention 3; the estimate will be recalculated after the next 500-update checkpoint.

No OOM occurred in either short benchmark. The retention-3 benchmark used about 2.54 GiB more peak reserved memory. The resumed live process showed 13,460 MiB total GPU memory usage at startup including the Windows/display context; monitor it and return to retention 2 at a verified checkpoint if memory pressure or OOM appears.

## Numerical check

Bitwise equivalence was not established. For retention 2, the candidate-to-baseline max checkpoint delta was 1.28e-4, versus 1.88e-4 for an unchanged-code repeat. For retention 3, candidate-to-baseline was 9.38e-5, versus 1.65e-4 for the unchanged-code repeat. This short comparison puts the observed drift within the repeat-run scale, but it does not prove long-run numerical or image-quality equivalence.

No loss formula, model code, config, data, precision, seed, optimizer, or learning-rate schedule changed. Only the per-process activation retention count changed from 2 to 3.

## Formal run checkpoint handoff

- The formal run reached and saved step 2,000 (0.43 epoch-equivalents); checkpoint snapshot SHA-256: 176D036146A2FA86327BEAB7D7A25DE2ABFABB22A1C57FB426573E15C4187519.
- The process was stopped after that complete checkpoint to free the GPU for the controlled measurement. The interruption exit code is nonzero because the process tree was deliberately terminated after the checkpoint; the saved checkpoint loaded with stage rl, step 2,000, seed 1234, and 50-epoch schedule.
- The formal run resumed from that checkpoint with retain-flow-activations 3. The resume log records the same effective config hash, cache hashes, seed, FP32, TF32=false, and 232,100-update target.
- Current resume process: PID 39332; run files remain under D:\2222\formal_mist_her2_spatial_dab_seed1234_20261215.

## Interpretation

The run is slow mainly because each sample executes a four-step flow objective plus full-path counterfactual PPO. The existing implementation uses about 19 U-Net calls per normal update with retention 2; retention 3 reduces that to 17. The RTX 5070 Ti remains compute-bound (roughly 83–96% utilization), so increasing data-loader workers is unlikely to help materially. Removing a counterfactual branch or reducing Euler steps would shorten training further but would change the algorithm and is not included here.

These are engineering throughput measurements only. No FID, SSIM, PSNR, Fiji Rave, or image-quality evaluation was run as part of this speed retest.
