# Formal MIST HER2 training run

- Locked source: formal/mist-her2-locked-ppo-20261129 at 082482984fa57a7de83f510b315b720ec57e2010.
- The run began locally on the RTX 5070 Ti using the locked config and a fresh cache.
- Cache verification: 4,642 official_train pairs; the index contains no test image entries. The separate 1,000-pair official_test cohort remains excluded from training.
- Flow target: 40 epochs / 185,680 updates. PPO target: 10 epochs / 46,420 groups, automatically scheduled only after a successful Flow completion.
- Effective precision: BF16 (torch.bfloat16), seed 1234, batch 1, crop 512, velocity limit 1.0, min reward spread 1e-5.
- At this update Flow has resumed from step 2,000 and reached step 11,500/185,680. The latest saved checkpoint SHA-256 is 7433d897a5a5dc24c3d0602204348d16ec94f602493dfd5983a1da66f14025a0.
- An early throughput estimate projected about 19 hours remaining for Flow plus 5-6 hours for PPO; this is provisional and will be revised from later checkpoints.
- Checkpoints, source data and generated cache are kept on local D: storage and are not included in Git. The official test set has not been evaluated.
- C: initially ran out of space during an incomplete cache build. The incomplete cache has no index, was moved under D:\2222\data, and is not used.
- Full machine-local provenance is in run_manifest.json; training and preparation logs are under logs/.

## Storage relocation and resume

All source images, image caches and pilot/formal weights are physically under D:\2222. The C: workspace paths datasets, data and runs are junctions to D:\2222 so repository commands keep working. Flow was paused at a saved step-2,000 checkpoint, its optimizer state was confirmed, then resumed from that checkpoint using the same cache index and locked settings. It has since resumed and reached step 11,500 with a fresh checkpoint; no test images were included in the cache.


## Resume update, 2026-11-29

Inspection found that Flow had stopped at step 46,000/185,680. The format 11 checkpoint includes both optimizer states; Flow has been resumed from that checkpoint. PPO has not started and the official test has not been run. Do not treat the partial Flow checkpoint as a completed formal model.


## Formal training and official evaluation complete, 2026-11-30

Flow reached 185,680 updates and PPO reached 46,420 groups. The final joint checkpoint was evaluated on all 1,000 official MIST HER2 pairs using native 1024x1024 images. The evaluation summary, per-pair metrics, evaluator and log are archived in official_test_20261130/. Mean 128 px regional support MAE was 0.2377 and mean DAB total relative error was 0.4822. See REPORT.md for interpretation limits. Weights and image outputs remain on D: and are not in Git.


## MAPS comparison metrics added, 2026-11-30

The final PPO checkpoint was also evaluated with the same repository MAPS-GAN comparison protocol: PSNR 11.3050, SSIM 0.0383, FID 330.8026, Rc 0.6324, Rp 0.2063, Rave 0.4194. Direct Fiji produced validated 1,000-row CSVs; its nonzero exit code is recorded. See MAPS_PROTOCOL_REPORT_20261130.md. This does not establish PPO improvement without a same-cohort Flow-only ablation.

