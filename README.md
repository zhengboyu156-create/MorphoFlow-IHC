# MorphoFlow-IHC — paired virtual IHC prototype

Experimental paired H&E → RGB IHC generation. The method uses paired images for regional expression supervision, without treating serial-section pixels as perfectly registered. The current HER2 quality and full-path configs compare phase-separated velocity means in 16 px windows; PPO evaluates 128 px regional DAB support/amount over four phases. **This is regional supervision, not cell-level ground truth.**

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

## Stain-palette configuration risk

The December 8 palette profile and the December 14 palette-plus-spatial-DAB profile enable a fixed H/DAB projection. A direct MIST-HER2 audit measured a mean CIELAB `a*` increase of **6.24** from the projection alone, with a matching red shift in generated tissue. The palette-enabled four-update preflight checks execution only; it does not address this color bias. Treat those configs as reproducibility candidates, not as fixes for red/pink color cast. See the [projection risk review](docs/experiments/PALETTE_PROJECTION_RISK_20261214.md) and [source diagnostic](https://github.com/zhengboyu156-create/MorphoFlow-IHC/blob/60565522332cf9f2c7435be1234ef34535a22b82/artifacts/maps_full_test_step57001_20261209/RESULTS.md).

For the next spatial-DAB run, [`configs/mist_her2_spatial_dab.json`](configs/mist_her2_spatial_dab.json) keeps the phase-regional CFM objective and DAB weights while disabling the fixed projection. Run [`validate_formal_spatial_dab_config.py`](scripts/validate_formal_spatial_dab_config.py) before training. This avoids the known projection shift path; generated color quality remains unverified. The generator still uses the same three losses and no coefficients were changed.

## Paired training

The MAPS-aligned image geometry is **512×512 shared-coordinate random crops for training, batch size 1, and native 1024×1024 full-image inference for evaluation**. Inference runs on the complete canonical image at the configured MPP. Large bottleneck attention evaluates queries in blocks against the same full-image keys and values, preserving global context. See [the protocol note](docs/MAPS_PROTOCOL_ADAPTATION_20261127.md) for the earlier 256-crop experiment provenance.

- **Misregistration-tolerant conditional flow matching** interpolates Gaussian noise and paired IHC while conditioning on paired H&E and marker. The HER2 quality configs compare phase-separated predicted and target velocity means in 16 px windows over four shifted grids (`flow_region`), retaining local tolerance without averaging across the previous 64 px span.
- **Inference-aligned auxiliary training** now uses the configured noise-to-image Euler rollout from independent Gaussian noise for PatchNCE and PatchGAN, matching the generation path used at inference. This removes the earlier target-containing, one-step CFM-bridge shortcut. The corrected objective costs more computation and requires a fresh run; earlier Flow40 checkpoints and metrics remain results of the shortcut variant.
- The Flow40 code audit and its effect on historical numbers are documented in [`FLOW40_TRAIN_EVAL_AUDIT_FIXES_20261128.md`](docs/experiments/FLOW40_TRAIN_EVAL_AUDIT_FIXES_20261128.md).
- The generator objective has three terms: phase-aware CFM, CUT-style PatchNCE, and IHC-only marker-conditioned PatchGAN. Generic quality configs use 0.1 weights for PatchNCE and PatchGAN; the corrected formal stain-palette profile explicitly uses weight 1 for each. PatchNCE uses same-position H&E/generated features as positives and other positions as negatives. The discriminator receives IHC RGB and marker only, avoiding a local H&E/IHC registration cue.
- **Segmentation-free morphology** projects H&E and IHC RGB into canonical hematoxylin structure before matching. A residual CNN with top-down FPN fusion extracts local features and three heuristic H/edge/context weights. They are not learned cell compartments or segmentation outputs. DAB is not passed to this structure encoder.
- **Policy-guided joint training** uses PPO or a direct objective with a coarse regional DAB support/amount reward computed from paired IHC. The MIST default pools 128 px ROIs (`reward_region`); the 32 px `region` remains the fine-scale diagnostic and policy-grid size. `single_step` is the existing default. The opt-in `counterfactual_time` candidate conditions the policy on flow time and compares a sampled action at one solver step against a zero-action counterfactual under the same input, noise, prefix and policy-mean suffix; inference applies policy means at every step. Both train jointly with Flow updates each minibatch. The candidate changes the PPO credit assignment, adds no generator loss, and is not part of the locked MAPS v1 protocol pending matched GPU efficacy tests.
- The [counterfactual-time pilot note](docs/experiments/COUNTERFACTUAL_TIME_PILOT.md) describes the experimental config, matched-arm run plan, computational trade-off, and evidence required before any formal use.
- The previously used binary feasibility gate and per-step gamut projection are disabled in the current training configs. A total-trajectory correction budget and bounded PPO action remain, but neither vetoes a rollout or optimizer pass.
- The [full-path counterfactual config](configs/mist_her2_full_path_counterfactual.json) samples one complete stochastic policy path and assigns each Euler action a terminal leave-one-step-out reward difference. Its previous hard-gated implementation **failed the two-seed 1,000-group screen**. The current code removes feasibility rejection, near-tie update skipping, and KL rollback: support/white regressions and reward spread instead provide continuous sample weights, and finite batches always execute PPO optimizer passes. This revised update rule is unvalidated and is a pilot candidate only; the [local execution plan](docs/experiments/LOCAL_CODEX_SOFT_PPO_VALIDATION_20261203.md) requires a new matched multi-seed GPU screen before any longer training.
- The full-path candidate sets `policy_control_space: "dab_only"`: PPO samples and scores one action channel and injects it only into the DAB coordinate of the stain-state velocity. The Flow vector field, regional reward, and three generator losses are unchanged; this adds no network, generator loss, or U-Net forward pass. The policy network retains its historical three-channel output tensor, so its parameter shapes remain compatible; under this config only output channel 1 (DAB) participates in the action distribution. **This constrains the direct policy intervention only**: state-dependent Flow updates and RGB gamut decoding can still change the final non-DAB appearance. The setting is a research candidate, not an efficacy result. The single-factor pilot config [mist_her2_formal_ppo1_dab_axis_pilot.json](configs/mist_her2_formal_ppo1_dab_axis_pilot.json) copies the formal objective and changes only this policy control space. `train-joint --resume` still requires an exact config match, so use it as a distinct run rather than silently changing a checkpoint's training objective.
- PPO samples four candidate trajectories per state by default. The reward-spread confidence weight is continuous; `signal_fraction` remains a diagnostic against the historical `min_reward_spread` scale and no longer controls whether an optimizer step runs. A truly tied batch has no reward-derived preference, so running the optimizer cannot manufacture a useful learning direction.
- The [H/DAB palette candidate](configs/mist_her2_stain_palette_flow.json) shares an H&E-derived optical-density source across CFM, policy collection and inference. It uses soft PatchGAN labels, aligns the shared U-Net auxiliary gradients with CFM, and restricts rendering to nonnegative H/DAB mixtures. The [short-run validation](docs/experiments/MORPHOLOGY_ANCHORED_FLOW_20261207.md) records the configurations and quality outcomes.

The implementation is compared with pinned official PyTorch references in [Implementation comparison](docs/IMPLEMENTATION_COMPARISON.md) and [Upstream code and licenses](docs/UPSTREAM.md). TorchCFM is called directly; the local paired PatchNCE and PatchGAN are adaptations of the official CUT and pix2pix designs. The PPO rollout/update code is a task-specific adaptation, not an imported official trainer.

See the [logic audit](docs/LOGIC_AUDIT_20261126.md) for the verified train/update flow and the remaining pair-registration and supervision limitations.

The [preformal experiment guide](docs/experiments/PREFORMAL_EXPERIMENT_GUIDE_20261128.md) records checks for the earlier two-stage experiment. MAPS evaluation also reports DAB global amount, histogram distance, and expression-aware 4×4/8×8/16×16 block diagnostics for comparison with StainNFT-style evaluation. **These are evaluation-only measurements: they are not generator losses, PPO rewards, or MorphoFlow method contributions.** The training code does not adopt StainNFT's curriculum-gated IoU/OD reward, UNI2 reward, or staged post-training procedure. The supplementary scores do not claim membrane localization: MIST serial-section pairs lack independently reviewed membrane masks and registration labels. UNI2 semantic similarity remains unavailable until its model weights and preprocessing are pinned.

**Joint MIST HER2 training is at the pilot stage.** The [MAPS comparison protocol](docs/experiments/MAPS_METRIC_EVALUATION_20261201.md) fixes training and official testing settings and reports SSIM, PSNR, FID and calibrated Fiji Rave. The [local verification runbook](docs/experiments/JOINT_LOCAL_VERIFICATION_20261130.md) includes matched controls, historical replay and membrane evaluation. The [December 1 local verification results](artifacts/joint_local_verification_20261201/RESULTS.md) include the audited pilot, sanitized run provenance and per-case metrics. The [candidate quality config](configs/mist_her2_quality.json) uses the `velocity_limit=1.0` selected in the exploratory PPO pilot.

### MIST HER2 configuration for periodic artifacts

Use [mist_her2_phase_cfm.json](configs/mist_her2_phase_cfm.json) for the revised objective. The original 64 px regional CFM compares a single mean per RGB channel, allowing periodic stripes with zero regional mean to cancel. The revised objective separates pixels by their position modulo the U-Net downsampling factor (8 px for this configuration), compares regional means for each position, and averages their squared discrepancies. It still uses the same four shifted windows and three generator loss terms. The configuration keeps the original PatchNCE, PatchGAN, PPO, and full-image inference settings.

The phase-only and candidate quality configs both use phase-aware CFM. Both can reuse the verified 4,642-pair RGB cache because its contents do not depend on the Flow objective.

### MIST HER2 image quality configuration

[mist_her2_quality.json](configs/mist_her2_quality.json) uses exactly three generator losses: phase-aware regional CFM, 0.1 × PatchNCE, and 0.1 × PatchGAN. It retains filtered downsampling, bilinear upsampling, and phase-aware regional matching. Its 16 px flow pooling window is aligned to the U-Net's 8 px downsampling lattice; `stain_inward_gradient` keeps gradients directed back into the valid OD range through the existing hard forward clamp on differentiable image paths. These are source-level design changes; their image-quality effect has not been GPU-validated.

- CFM learns in a three-channel optical-density basis consisting of hematoxylin, DAB, and a residual color direction. The complete basis preserves RGB information. CFM compares phase-separated 16 px regional velocities in these coordinates, with no separate stain endpoint loss. Flow and PPO operate in this space, and the solved state is converted to RGB before PatchNCE, PatchGAN, PPO reward scoring, and image export.
- PatchNCE compares one descriptor per location. Each descriptor includes the projected morphology features and a unit-normalized, fixed hematoxylin edge descriptor. This makes signed edge and contrast information visible to the existing contrastive objective. The reference IHC supplies only a global scale for the edge descriptors; input H&E supplies their positions.
- PPO retains the original regional support and amount reward, including its existing 0.2 amount weight. The novel flow coordinates do not require additional reward terms.

Use a short, matched `train-joint` pilot to compare the original RGB, phase-only, and candidate quality configs. Within each setting, compare PPO training with `train-joint --zero-action` using the same initialization, seed, cache, and group count.

The paired IHC image supplies a DAB proxy map during training. The current quality configs compare phase-separated velocity averages in 16 px windows, while PPO compares DAB support fraction and amount at the coarse `reward_region` scale (128 px by default). Both use four shifted grids. CFM's sampling-phase groups target periodic error; tolerance to real misregistration remains to be measured. H&E-conditioned PatchNCE encourages structure preservation.

### Optional CFM grouping for white clipping

[mist_her2_quality_white_cfm.json](configs/mist_her2_quality_white_cfm.json) selects `phase_regional_white` for a matched pilot against `mist_her2_quality.json`. For the linear CFM bridge, the predicted endpoint in each RGB optical-density channel is the reference density plus `(1 - t)` times the projected velocity error. In each phase-window and channel, pool the errors for reference densities at or above the existing `tissue_od` threshold whose predicted endpoint reaches the white clipping boundary. Pool the remaining errors separately. Average the two squared means by their valid pixel counts. The split is computed in FP32 without differentiating through the assignments.

This replaces the CFM statistic and expresses its velocity residual in RGB optical-density channels. It reuses the existing tissue threshold. The quality configuration continues to use CFM + `0.1 × PatchNCE` + `0.1 × PatchGAN`. Use the same cache, seeds, training groups, and inference settings for the pilot. The MAPS evaluation records SSIM, PSNR, FID and Rave. Track white clipping on reference tissue alongside the four metrics before selecting a candidate. In the four-update CPU smoke, this configuration completed training and evaluation on three held-out native images. White saturation on reference tissue increased by 0.072 percentage points. That run establishes the integration path; pilot efficacy remains unverified. [Smoke measurements](artifacts/white_grouped_cfm_20261201/measurements.json)



### Current flow and decoder settings

The HER2 quality and full-path configs reduce CFM pooling from 64 px to 16 px while preserving the 8 px U-Net phase grouping. This narrows the area in which opposing velocity errors can cancel, while avoiding exact pixel registration assumptions for serial sections. The stain decoder keeps hard clipping in the forward pass, but the configs enable its existing inward-gradient rule so auxiliary image losses can correct out-of-range OD predictions. The PPO full-path update remains continuous: every finite batch participates with soft sample weights; there is no quality-based rejection gate. These source changes have not yet been validated on GPU, so they should not be described as proven image-quality improvements.

## Setup and run

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone --recurse-submodules --branch fix/ppo-inference-white-protection-20261202 https://github.com/zhengboyu156-create/MorphoFlow-IHC.git
cd MorphoFlow-IHC
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install numpy Pillow scipy POT pytest
python -m pip install --no-deps -e third_party/torchcfm -e third_party/torchdiffeq -e .
python -m pytest -q
```

Fetch the pilot images with Git LFS before preparing the cache. The cache stores full canonical RGB images. For pilot work, build the cache from a subset of the official training cohort and preserve the fixed, grouped pilot holdout. With the bundled manifest, `prepare` verifies training-image bytes and caches all 4,642 official training pairs. `train-joint` initializes Flow and PPO together and saves a resumable joint checkpoint. Its run signature binds the cache index, batch size, seed, effective precision, schedule, and epoch horizon. It cannot resume a two-stage checkpoint.

Use `train-joint --maps-protocol` with the complete official cache for the fixed comparison training settings. Use `python -m scripts.evaluate_maps --maps-protocol` on the completed epoch-50 checkpoint for the official 1,000-pair comparison. Training keeps the rolling checkpoint at the requested output path and also writes a full-state `*_epoch_NN.pt` snapshot at each completed epoch, including optimizer states for exact resume. Commands and development controls are in the [MAPS comparison protocol](docs/experiments/MAPS_METRIC_EVALUATION_20261201.md).

For the spatial DAB configuration, [benchmark FP32 training speed, memory, and numerical drift](docs/experiments/JOINT_FLOW_SPEED_20261213.md) on the target GPU. On a 16 GB RTX 5070 Ti, retention 2 is the measured starting point; retention 3 is faster but used 11.61 GiB of peak reserved memory. The training option remains opt-in, and its default of 0 keeps the original activation checkpointing schedule. The speed benchmark includes a same-baseline repeat because bitwise CUDA results can vary across fresh processes; a close repeat does not prove long-run equivalence. Pass the option again on resume.

The same runbook describes a source-disjoint holdout, batch-boundary resume, and the opt-in stain rendering gradient pilot.

The [design audit](docs/experiments/FLOW_DESIGN_AUDIT_20261128.md) records historical two-stage evaluation commands. In coupled training, each minibatch first attempts a PPO update from the current generator's regional reward, then updates Flow and the critic. A low-signal PPO group skips its PPO update and still updates the generator.

On the first batch and at checkpoint intervals, PPO training logs the deployment mean action versus zero correction on the training batch using the same noise and generator before the Flow update. Positive `mean_minus_zero_reward` or `mean_minus_zero_fine_support_score` favors the mean action on that batch. For a held-out image, repeat `infer` with the same checkpoint, input and seed, adding `--disable-policy` and choosing different PNG and map paths. The same-checkpoint comparison isolates the inference-time correction.
