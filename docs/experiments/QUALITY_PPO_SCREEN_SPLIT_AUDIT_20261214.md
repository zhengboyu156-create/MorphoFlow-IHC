# Frozen exploratory pair list for PPO preflight (2026-12-14)

## Freeze

- Code/plan commit: `3547c221517e32766547f48f39084c6834fa3fc6`
- Source manifest: `datasets/MIST_HER2/manifest.csv`
- Source manifest SHA-256: `bd667a845ddf15071815c6f31a042d190abc353ecf2c14f5cfc5f6d8c6695571`
- Frozen pair list: [dev_pairs.json](../../artifacts/quality_ppo_efficacy_preflight_20261214/dev_pairs.json)
- Pair-list SHA-256: `B549F9B66406669E3725B5FB3982E39B7C2DF3FF3AC11BB54E6F0FB448F4BCB8`
- Pairs: 1,000 matched `valA/valB` images, sorted by `source_prefix/filename`; 60 source prefixes.
- Every input image exists, and its byte count and SHA-256 match the tracked manifest.
- Data root used locally: `D:\2222\datasets\MIST_HER2`.

## Interpretation

This is the official MIST-HER2 test split, which has already appeared in historical repository evaluations. It is frozen here as an **exploratory internal screen** so all seeds and conditions use the same 1,000 inputs and pair-specific noise. It is not an untouched confirmation set, patient-independent validation, or external generalization evidence. The 60 test source prefixes overlap the 61 training source prefixes, so source-prefix separation is not achieved by this public split.

No image contents or model weights are included in the Git artifact. Paths in the JSON are absolute local paths and must be remapped if the dataset is stored elsewhere.

