# Local Codex validation plan: soft, always-attempt PPO

## Purpose

Validate the revised PPO update rule after removing hard action eligibility, low-reward-spread update skipping, KL rollback, and per-step gamut projection from the full-path candidate. This is a development pilot only. **Do not start the 50-round formal run or evaluate/select on the official test set.**

The intended behavior is:

- Every finite PPO minibatch executes its configured optimizer passes.
- Candidate actions remain in the PPO objective. Reward-spread confidence and paired fine-scale support/white changes only assign continuous weights; they do not veto the batch or an optimizer pass.
- PPO's clipped surrogate still limits each sample's policy-ratio contribution. KL is logged but does not roll back an update.
- A batch with exactly tied outcomes has no reward-derived preference. The optimizer still runs, but no method can infer a quality-improving direction from identical returns.
- Nonfinite rewards, gradients, or model state remain numerical errors and must fail loudly rather than corrupt a checkpoint.

## 1. Verify code and environment

Inspect branch, HEAD, worktree, local datasets, cached checkpoints, and device before changing anything. Preserve all existing local work. Check that old configs/checkpoints containing `policy_counterfactual_feasibility_gate` or `kl_limit` still load through the migration path.

Run:

```bash
git status --short --branch
git rev-parse HEAD
python --version
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'no CUDA')"
python -m compileall -q morphoflow_ihc scripts tests
python -m pytest -q tests/test_policy_training_diagnostics.py tests/test_pipeline.py tests/test_maps_evaluation.py
python -m pytest -q
git diff --check
```

Do not treat compile-only or CPU-only results as GPU efficacy. In the tests, explicitly verify that (a) an exact-tie PPO batch reports signal fraction zero but still records optimizer passes, (b) a finite update whose KL exceeds the historical `0.02` value is retained, (c) every soft quality weight is positive and at most one, (d) a worse fine-scale support/white outcome gets less weight than its matched no-op, and (e) legacy checkpoint/config migration works.

## 2. Matched two-seed pilot

Use the same frozen training cache and development split as the previous full-path pilot if they are still locally available and checksum-identical. Prior use of the 123-pair development set makes it exploratory, not confirmatory. Source prefixes are not verified patient IDs. If the original files or hashes differ, stop and document the mismatch instead of silently substituting data.

Run seeds `1234` and `5678`, FP32, batch size 1, identical initialization and pair order. Use three arms:

1. `zero_action`: flow and critic update normally; no policy is applied.
2. `soft_time`: `counterfactual_time`, with soft update/quality weighting and no hard gamut projection.
3. `soft_full_path`: `full_path_counterfactual`, with the same settings as `soft_time` except trajectory-credit mode.

For both policy arms, use an identical config except `policy_trajectory_mode`. Run `--groups 3424 --epochs 50 --batch 1 --amp fp32 --no-time-limit`. If the local cache is no longer 3,424 pairs, use one complete cache pass only after documenting the actual cache size and setting the same group budget for all arms.

For every training group, keep JSON logs and checkpoints. Report optimizer-pass attempts, signal fraction (diagnostic only), mean soft quality weight, KL, runtime, and true peak GPU memory. Confirm that `accepted` counts optimizer passes, not quality-approved samples, and that no finite batch was skipped because of reward spread or rolled back because of KL.

## 3. FID + Rave evaluation

Use only FID and Fiji Rave as quantitative image-quality selection metrics. Lower FID is better; higher Rave is better. Do not calculate or use SSIM or PSNR for screening. Keep code/test integrity, provenance, and a small visual artifact check as quality-control checks, not as additional ranking metrics.

Do not reuse the current 123-pair FID values to select a model: the run emitted a singular-covariance warning, so those estimates are unstable. Before a new FID-based screen, establish a sufficiently large, frozen, source-disjoint validation cohort (with patient-level separation verified where IDs exist), or stop and report that FID selection is not statistically supportable with the available cohort. Do not substitute the official test set for validation or tune a new feature extractor on it. Preserve the actual Fiji Rave calculation and coverage/integrity audit.

Freeze the FID implementation, feature weights/hash, image preprocessing, sample count, inference seeds, and acceptance rule before evaluating candidates. Compare generated IHC and reference IHC distributions using exactly the same cohort and sample count across arms. Report per-seed FID and Rave with predeclared uncertainty intervals; bootstrap at the verified patient/source-group level when group identities are available. A candidate qualifies for promotion only when FID decreases and Rave increases in both seeds, with paired uncertainty intervals supporting both directions. If either metric conflicts or its change is within uncertainty, do not promote. Freeze any minimum effect sizes using independent repeatability data before the screen; do not derive them from the candidate run.

Interpret these contrasts separately using the same two metrics:

- Soft PPO training effect: policy-off FID/Rave from each policy-trained checkpoint versus zero-action.
- Inference policy effect: policy-on versus policy-off FID/Rave from the same checkpoint.
- Full-path credit assignment: soft-full-path versus soft-time FID/Rave under matched settings.

These metrics evaluate distribution similarity and task-specific staining performance; neither alone proves cell-level membrane localization, clinical correctness, or absence of visible artifacts. A passing development pilot still does not establish source/patient generalization or authorize formal training. Do not reinterpret the already completed 2026-12-04 screen under this newly stated rule; its frozen report remains the historical record.

## 4. Archive

Write `RESULTS.md`, frozen `screening_rules.md`, per-seed FID and Rave summaries with uncertainty analysis, training JSONL, environment manifest, SHA-256 provenance, Fiji coverage audit, and a concise explanation of test limitations under a new `artifacts/soft_ppo_validation_<date>/` directory. Omit SSIM and PSNR from the new evaluation report and decision table. Do not commit images, patient identifiers, or model weights. Clearly separate code-path tests from measured FID/Rave efficacy.
