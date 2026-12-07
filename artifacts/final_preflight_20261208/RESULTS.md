# Final preflight result: evidence insufficient

**Decision: do not launch the formal 50-epoch run for the endpoint DAB candidate.** The preflight stopped at Stage 0, before creating a development split, candidate/control configs, or running any GPU experiment.

## Data exposure gate

- The verified official training cache has 4,642 `official_train` pairs across 61 source prefixes (`index.json` SHA-256: `6819928e5488259264fbf99ac99169f1204aa1bbbcf81dd7e7c35387c763187e`). The completed prior formal run records all 4,642 as training pairs.
- The local MIST manifest contains 60 source prefixes in the official test split. Metadata-only comparison shows all 60 overlap the training cache. The previous full evaluation used all 1,000 official test pairs. This audit did not open, infer on, or inspect official test images.
- After excluding the 60 prefixes seen in the prior official-test evaluation, the cache has an upper bound of one remaining prefix and one pair; earlier pilot exposure could reduce that further. The execution sheet requires at least 2,049 development pairs across 20 previously unexposed prefixes. The requirement cannot be met from the local official training cohort.
- Source prefixes are not verified patient IDs. This audit therefore provides no patient-independent validation claim.

## Engineering checks

- Environment: NVIDIA RTX 5070 Ti; PyTorch 2.7.1+cu128; CUDA 12.8; Fiji launcher present.
- `compileall`: passed.
- `git diff --check`: passed.
- `pytest`: 100 passed, 3 failed because this isolated worktree has no `datasets/MIST_HER2/manifest.csv` at the repository-relative path required by those tests. The failures are environment/data-manifest availability failures; a full test pass is not claimed.
- Formula/gradient checks for this exact run: not run. No training or GPU efficacy comparison was launched.

## Interpretation

The 0.5 versus 0.0 endpoint-DAB comparison has no eligible development cohort under the frozen rules. The earlier 11-pair result remains exploratory and does not meet the minimum sample or source-prefix gate. No metrics from that earlier run are reclassified as confirmation. No official test data were used to choose or adjust settings during this preflight.

The candidate `flow_dab_mass_weight=0.5` and control `0.0` run configs were not generated, no checkpoints or predictions were created, and no formal training was started. A new independent dataset/source cohort is required before this comparison can support a formal-training decision.
