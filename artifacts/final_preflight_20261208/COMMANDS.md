# Commands and actions

Branch: `fix/morphology-anchored-flow-20261207`; preflight document commit: `0f26e08fdc8c47ae9f089dd631dddc92c3689075`.

Commands actually run:

```powershell
git fetch origin fix/morphology-anchored-flow-20261207
git worktree add --track -b fix/morphology-anchored-flow-20261207 <isolated-worktree> origin/fix/morphology-anchored-flow-20261207
E:\anaconda3\python.exe -m pytest -q
E:\anaconda3\python.exe -m compileall -q morphoflow_ihc scripts tests
git diff --check
```

The training-cache index and manifest metadata were counted without loading any image arrays. The manifest comparison used only split/source-prefix metadata. Official `valA`/`valB` image files were not read or previewed during this preflight.

Full `pytest` result: 100 passed, 3 failed because the isolated worktree lacked the repository-relative MIST manifest expected by three MAPS protocol tests. `compileall` and `git diff --check` passed.

No source-split builder, candidate/control training command, inference, FID, Fiji run, or formal-training command was executed. The execution sheet’s training commands were intentionally not launched after the Stage 0 exposure gate failed.
