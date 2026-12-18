# DAB mass, PPO KL and alignment preflight

## Changes

The opt-in profile `configs/mist_her2_spatial_dab_ridge_mass_pilot.json` builds on
the ridge pilot. The existing local DAB distance now includes a multiscale
absolute-depth comparison. It compares log(1 + mean DAB / (0.1 × marker scale))
on approximately 16px, 64px and whole-crop grids, using a smooth robust penalty.
The local structure distance still contributes. These terms reuse the same
generated endpoint and paired target in Flow and PPO. No extra generator
loss or U-Net rollout was introduced. The new objective changes the method;
old profiles and checkpoints are not silently migrated.

The profile retains the existing separated-peak alignment confidence and
confidence-scaled motion, and the existing backtracking limit of 0.05 on
mean joint policy KL on sampled observations. This is not a bound on every
individual action or on unseen observations. The alignment score is not
registration ground truth. Low confidence remains a limitation.

## Verification

- Full CPU regression: 241 passed. Compilation and diff checks passed.
- Two joint updates on 128px crops of the local training cache completed.
- One joint update on a native 512px training crop with the candidate's
  512px configuration completed on CPU FP32. No skipped generator/critic
  updates or nonfinite gradients were reported. PPO accepted two passes;
  reported KL was about 9.33e-7.
- The resulting checkpoint, Flow/critic/PPO optimizer states and model tensors
  loaded successfully and were finite.
- Four training crops were tested with synthetic 0.4× and 1.6× DAB depth.
  At the exact target the loss and scale gradient were zero. Understaining
  produced negative scale gradients on all four; overstaining produced
  positive ones. Equal-mass flattening still incurred nonzero loss.
- Mean alignment confidence on these four crops ranged from 0.022 to 0.054;
  the fraction above 0.5 was zero. No claim of accurate alignment follows.

The cache contained four pairs. Synthetic perturbations test formula behavior,
not trained image quality. No CUDA device was available. GPU memory, throughput,
FID, Rave, membrane continuity and strong/weak calibration after training
remain unverified. Do not treat these checks as a guarantee of formal results.

## Local checks

From the repository root, using a fresh output path and the actual training
cache, run the CPU sensitivity check and then a bounded GPU smoke on the
formal geometry. Replace the paths with local ones.

```powershell
python -m scripts.check_dab_ridge_mass --cache "D:\\PATH_TO_CACHE" --config configs/mist_her2_spatial_dab_ridge_mass_pilot.json --count 4 --device cpu
python -m pytest -q
python -m morphoflow_ihc train-joint --cache "D:\\PATH_TO_CACHE" --config configs/mist_her2_spatial_dab_ridge_mass_pilot.json --output "D:\\NEW_PREFLIGHT\\joint.pt" --maps-protocol --epochs 50 --groups 100 --seed 1234 --batch 1 --amp fp32 --workers 4 --retain-flow-activations 2 --no-time-limit
```

The GPU command is a 100-update preflight, not a 50-epoch run. It requires the
full official training cache for MAPS protocol validation. Check finite
losses, skipped updates, accepted PPO steps and checkpoint loading. Stop any
other GPU training before running it. For actual quality evidence evaluate
trained outputs with fixed inputs and noise, including strong/weak DAB and
membrane structure. Do not tune against the already inspected official test set.
