# Formal training progress snapshot

Snapshot time: 2026-12-08 12:24 Asia/Shanghai
Branch: `fix/morphology-anchored-flow-20261207`
Training process: PID `77480`, alive at snapshot time.

- **Progress:** 10 complete epochs; epoch 11 is in progress (about 20% of the 50-epoch run).
- **Latest durable checkpoint:** `D:\2222\formal_morphology_anchored_flow_fp32_seed1234_20261208\formal.pt`, saved 12:11 local time and containing 10 completed epochs plus progress into epoch 11.
- **Errors:** stderr is empty. No NaN or Inf among the 48 logged loss/reward records.
- **GPU:** RTX 5070 Ti, about 4.1 GB allocated and 91% utilization at the live check.
- **Loss trend across the first 10 versus latest 10 logged observations:** Flow CFM mean 0.151 to 0.108, with occasional finite batch spikes up to 0.47; PatchNCE 0.651 to 0.178; discriminator 0.608 to 0.700; generator adversarial 1.228 to 0.677. These are sampled batch logs, not epoch means; the CFM spikes are not a sustained divergence in the current record.
- **PPO:** the first update had no measurable signal, while the latest 10 logged observations all had nonzero signal. Cumulative diagnostic through the latest checkpoint shows signal for 99.998% of observations. This is training-batch evidence only, not held-out efficacy.
- **Schedule:** learning-rate factor remains 1.0 as expected in the first 40 epochs.

At the observed pace, roughly 41 hours remain, with completion around the morning of 2026-12-10 if throughput and GPU availability stay similar. The raw stdout snapshot is stored alongside this report; the live log remains on D:.