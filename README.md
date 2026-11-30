# MorphoFlow-IHC — paired RGB flow prototype

Experimental paired H&E → RGB IHC generation. The method uses paired images for regional expression supervision, without treating serial-section pixels as perfectly registered. Conditional flow matching compares 64 px region averages over four grid phases, the PatchGAN sees IHC and marker only, and PPO evaluates 128 px regional DAB support/amount over four phases. **This is regional supervision, not cell-level ground truth.**

## Training data

MIST HER2 images and their provenance are documented in [datasets/MIST_HER2](datasets/MIST_HER2/README.md); images use Git LFS. The dataset's original license and citation requirements apply separately from this repository's code license. Training requires paired H&E/IHC rows sharing a `pair_id`. A group must not cross splits; use patient IDs where available. A filename prefix is not necessarily a patient ID.

Example training manifest (`group` examples are illustrative):

```csv
path,marker,group,domain,split,pair_id,mpp
he/p001.png,,slide-01,HE,train,pair-001,0.4661
ihc/p001.png,HER2,slide-01,IHC,train,pair-001,0.4661
he/p002.png,,slide-02,HE,val,pair-002,0.4661
ihc/p002.png,HER2,slide-02,IHC,val,pair-002,0.4661
```

`prepare` also accepts the bundled MIST provenance manifest directly. The MIST authors specify 4,642 HER2 training pairs and 1,000 test pairs, with no separate official validation set; in this archive the official test cohort is named `valA/valB`. The loader preserves the official cohorts as 4,642 train / 1,000 test pairs and does not create a validation split. `source_prefix` is not treated as a patient ID. Only training pairs are written to the training cache. The official test set should be evaluated only after training choices are fixed. The example pixel spacing and DAB evaluation threshold should be verified for each dataset.

## Paired training

The MAPS-aligned image geometry is **512×512 shared-coordinate random crops for training, batch size 1, and native 1024×1024 full-image inference for evaluation**. Inference runs on the complete canonical image at the configured MPP. Large bottleneck attention evaluates queries in blocks against the same full-image keys and values, preserving global context. See [the protocol note](docs/MAPS_PROTOCOL_ADAPTATION_20261127.md) for the earlier 256-crop experiment provenance.

- **Regionally tolerant conditional flow matching** interpolates Gaussian noise and paired IHC while conditioning on paired H&E and marker. Instead of pixelwise velocity MSE, it compares predicted and target velocity averages in 64 px regions over four half-window grid phases (`flow_region`).
- **Inference-aligned auxiliary training** now uses the configured noise-to-image Euler rollout from independent Gaussian noise for PatchNCE and PatchGAN, matching the generation path used at inference. This removes the earlier target-containing, one-step CFM-bridge shortcut. The corrected objective costs more computation and requires a fresh run; earlier Flow40 checkpoints and metrics remain results of the shortcut variant.
- The Flow40 code audit and its effect on historical numbers are documented in [`FLOW40_TRAIN_EVAL_AUDIT_FIXES_20261128.md`](docs/experiments/FLOW40_TRAIN_EVAL_AUDIT_FIXES_20261128.md).
- The generator objective remains regional CFM + `0.1 ×` CUT-style PatchNCE + `0.1 ×` IHC-only marker-conditioned PatchGAN. PatchNCE uses same-position H&E/generated features as positives and other positions as negatives. The discriminator receives IHC RGB and marker only, avoiding a local H&E/IHC registration cue.
- **Segmentation-free morphology** projects H&E and IHC RGB into canonical hematoxylin structure before matching. A residual CNN with top-down FPN fusion extracts local features and three heuristic H/edge/context weights. They are not learned cell compartments or segmentation outputs. DAB is not passed to this structure encoder.
- **Policy-guided joint training** uses PPO or a direct objective with a coarse regional DAB support/amount reward computed from the paired IHC. The MIST default pools 128 px ROIs (`reward_region`); the 32 px `region` remains the fine-scale diagnostic and policy-grid size. PPO updates the policy on 4-step policy-guided trajectories; the policy mean guides PatchNCE and adversarial losses during the PPO Flow update, and the reward is not added as a fourth generator term.
- PPO samples four candidate trajectories per state by default and normalizes advantages within that candidate group. A group is skipped when its max–min reward spread is below `min_reward_spread` (default `1e-5`). The count is configurable as `trajectory_candidates`; more candidates increase the chance of observing a meaningful ranking without weakening the low-signal guard. Logs expose reward spread and informative-group fraction.

The implementation is compared with pinned official PyTorch references in [Implementation comparison](docs/IMPLEMENTATION_COMPARISON.md) and [Upstream code and licenses](docs/UPSTREAM.md). TorchCFM is called directly; the local paired PatchNCE and PatchGAN are adaptations of the official CUT and pix2pix designs. The PPO rollout/update code is a task-specific adaptation, not an imported official trainer.

See the [logic audit](docs/LOGIC_AUDIT_20261126.md) for the verified train/update flow and the remaining pair-registration and supervision limitations.

The [preformal experiment guide](docs/experiments/PREFORMAL_EXPERIMENT_GUIDE_20261128.md) records checks for the earlier two-stage experiment.

For the joint MIST HER2 experiment, use the [formal lock sheet](docs/experiments/FORMAL_MIST_HER2_LOCK_PPO1_20261129.md) and [image quality config](configs/mist_her2_quality.json). The configuration uses the `velocity_limit=1.0` selected in the exploratory PPO pilot.

### MIST HER2 configuration for periodic artifacts

Use [mist_her2_phase_cfm.json](configs/mist_her2_phase_cfm.json) for the revised objective. The original 64 px regional CFM compares a single mean per RGB channel, allowing periodic stripes with zero regional mean to cancel. The revised objective separates pixels by their position modulo the U-Net downsampling factor (8 px for this configuration), compares regional means for each position, and averages their squared discrepancies. It still uses the same four shifted windows and three generator loss terms. The configuration keeps the original PatchNCE, PatchGAN, PPO, and full-image inference settings.

The phase-only config is available for comparisons. The formal image quality config below also uses phase-aware CFM. Both can reuse the verified 4,642-pair RGB cache because its contents do not depend on the Flow objective.

### MIST HER2 image quality configuration

[mist_her2_quality.json](configs/mist_her2_quality.json) uses exactly three generator losses: regional CFM, 0.1 × PatchNCE, and 0.1 × PatchGAN. It retains filtered downsampling, bilinear upsampling, and phase-aware regional matching.

- CFM learns in a three-channel optical-density basis consisting of hematoxylin, DAB, and a residual color direction. The complete basis preserves RGB information. CFM compares regional velocities in these coordinates, with no separate stain endpoint loss. Flow and PPO operate in this space, and the solved state is converted to RGB before PatchNCE, PatchGAN, PPO reward scoring, and image export.
- PatchNCE compares one descriptor per location. Each descriptor includes the projected morphology features and a unit-normalized, fixed hematoxylin edge descriptor. This makes signed edge and contrast information visible to the existing contrastive objective. The reference IHC supplies only a global scale for the edge descriptors; input H&E supplies their positions.
- PPO retains the original regional support and amount reward, including its existing 0.2 amount weight. The novel flow coordinates do not require additional reward terms.

Start Flow and PPO together with `train-joint` and a fresh checkpoint path. The [formal run commands](docs/experiments/FORMAL_MIST_HER2_LOCK_PPO1_20261129.md#启动命令) schedule the first 40 epochs at constant learning rates and the final 10 at linearly decaying rates. Both stages of the update are attempted from the first epoch. The original RGB and phase-only configurations remain available for comparisons.

The paired IHC image supplies a DAB proxy map during training; no manual cell masks or expression labels are required. CFM compares regional velocity averages at 64 px, while PPO compares DAB support fraction and amount at the coarse `reward_region` scale (128 px by default). Both use four shifted grid phases. This reduces sensitivity to small local shifts and grid-origin effects; it cannot correct large/nonrigid mismatch or identify the exact positive cell. H&E-conditioned PatchNCE separately encourages structure preservation.

## Setup and run

```bash
git clone --recurse-submodules --branch experiment/joint-flow-ppo-each-epoch-20261130 https://github.com/zhengboyu156-create/MorphoFlow-IHC.git
cd MorphoFlow-IHC
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install numpy Pillow scipy POT pytest
python -m pip install --no-deps -e third_party/torchcfm -e third_party/torchdiffeq -e .
python -m morphoflow_ihc prepare --manifest datasets/MIST_HER2/manifest.csv --config configs/mist_her2_quality.json --output data/cache_mist_her2_joint_ppo1
python -m morphoflow_ihc train-joint --cache data/cache_mist_her2_joint_ppo1 --config configs/mist_her2_quality.json --output runs/formal_mist_her2_joint_ppo1_seed1234/joint.pt --device cuda --epochs 50 --seed 1234 --batch 1 --amp auto --no-time-limit
python -m morphoflow_ihc infer --checkpoint runs/formal_mist_her2_joint_ppo1_seed1234/joint.pt --image data/he.png --marker HER2 --seed 1234 --output prediction.png --maps prediction.npz
python -m pytest -q
```

The cache stores full canonical RGB images. For the official MIST run, build a fresh cache with `prepare` to verify training image bytes against the manifest; only the 4,642 train pairs are used. `train-joint` initializes Flow and PPO together and saves a resumable joint checkpoint. Its run signature binds the cache index, batch size, seed, effective precision, schedule, and epoch horizon. It cannot resume a two-stage checkpoint.

The [design audit](docs/experiments/FLOW_DESIGN_AUDIT_20261128.md) records historical two-stage evaluation commands. The current coupled protocol starts the Flow generator and PPO policy together with `train-joint`; on every minibatch it updates the policy from the current generator's regional reward, then updates Flow/critic using that policy. This continues for all 50 epochs (40 constant-LR + 10 linear-decay). A low-signal PPO group skips only its policy update; the CFM generator update still runs.

The first training batch and checkpoint intervals log the deployment mean action versus zero correction using the same noise and generator. Positive `mean_minus_zero_reward` or `mean_minus_zero_fine_support_score` favors the mean action on that batch. For a held-out image, repeat `infer` with the same checkpoint, input and seed, adding `--disable-policy` and choosing different PNG and map paths. The same-checkpoint comparison isolates the inference-time correction.
