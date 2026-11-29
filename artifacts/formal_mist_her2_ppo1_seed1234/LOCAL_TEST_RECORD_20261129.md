# Local Test Record - 2026-11-29

## Scope

This record separates the repository test suite from the locked official MIST test-set evaluation. It does not claim model efficacy or completion of the formal run.

## Repository tests

- Command: `python -m pytest -q`
- Result: **28 passed in 9.25s**
- Source revision: `082482984fa57a7de83f510b315b720ec57e2010`
- Runtime: Python 3.12.4, PyTorch 2.7.1+cu128, CUDA available; NVIDIA GeForce RTX 5070 Ti.

## Formal training state observed

- Flow had resumed from step 46,000 toward 185,680 with the locked cache index and seed 1234.
- At the observation time (2026-11-29 10:48 Asia/Shanghai), process 58132 was still alive and the GPU showed active compute. The log had not yet recorded a step after the resume-start event, so no additional completed-step count is claimed here.
- PPO had not started; no final joint checkpoint existed.
- The locked 1,000-pair official test-set evaluation was **not run**, because the complete Flow+PPO model was not ready.

## Interpretation

The 28 passing tests establish only that the current test suite passes in this local environment. They do not establish that the trained model has completed, that PPO is effective, or that formal test metrics are acceptable. Keep this record with the experiment provenance; do not upload weights, caches, source images, or generated image outputs to Git.
