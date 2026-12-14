# PPO mechanism screen on the five-update smoke checkpoint (2026-12-14)

## Conclusion

This is a **single-pair mechanism diagnostic**, not an image-quality evaluation. The synthetic positive/negative DAB intervention changed estimated DAB in the expected direction. The learned policy's action on the five-update checkpoint was extremely small and performed essentially the same as a norm-preserving spatial permutation. Per the efficacy-preflight stop rule, the planned three-seed training screen was not started.

This does **not** prove PPO cannot learn: the checkpoint contains only five updates (0.00108 epoch-equivalents). The plan's phrase “action close to zero” has no frozen numeric cutoff or minimum training duration, so this result should be called **inconclusive for PPO efficacy**, not a definitive PPO failure.

## Frozen inputs and code

- Diagnostic script commit: `c0298e1827b2be5baad50635ba5e14e3eb247f22`
- Plan commit: `5066977`
- Config: `configs/mist_her2_spatial_dab.json`, SHA-256 `635438cd2305ebb9fc68098b7e9800be7f0c066d3695ebf64ec7e24e9afa1248`
- Checkpoint: step 5, SHA-256 `E41E807D14592291CFD612E8B1F20B66685B0FAB7716378FAA5806AAAFABB0C9`
- Prior checkpoint: step 4, the same configuration; used only for the policy-parameter delta.
- H&E/IHC pair: `100M2004069/100M2004069_10_12.jpg`, from trainA/trainB, source prefix `100M2004069`; H&E SHA-256 `ae07966a7c75199b371dacb30d78eff26263128a1b63e0815f389a8ff6f6ad91`; IHC SHA-256 `b8ed762b036664af8ca073f1ef524b53e9074cc4e0563ef42849a1153cc1d310`.
- Fixed inference seed: 1234. Same model, input, noise and native 1024×1024 dimensions for all conditions.
- Spatial shuffle permutes the learned action-map values at each Euler step; the L2 norm is preserved to relative error at most `9.4e-8`.
- Synthetic action magnitude: `+0.1/-0.1` on the DAB channel at each Euler step.

## Results

- Repeating policy-on inference produced identical RGB8 output: MAE 0, maximum absolute difference 0.
- Learned action mean per step was about `+1.56e-4` with RMS `1.56e-4`, versus configured action standard deviation `0.2` (about 0.078%). Its spatial standard deviation was only `3.2–3.6e-6`; the field was nearly uniform.
- Policy parameter delta from step 4 to step 5: relative L2 `8.11e-5`; all 6 policy tensors changed.
- Policy-on vs zero-action: RGB01 MAE `1.39e-6`, DAB MAE `2.78e-6`; paired reward `0.82145292` vs `0.82144845` (delta `+4.47e-6`).
- Policy-on vs shuffled: RGB01 MAE `1.92e-7`, DAB MAE `1.60e-7`; reward was identical at displayed precision (`0.82145292`). The learned action did not show a measurable advantage over the equal-norm spatial shuffle on this pair.
- Synthetic intervention direction passed: tissue DAB mean was `0.031393` for +0.1, `0.029614` for zero, and `0.027848` for −0.1. Corresponding rewards were `0.824270`, `0.821448`, and `0.818631`. This confirms the direct DAB control path, not PPO learning.
- No FID, SSIM, PSNR, Rave, multi-pair analysis, or expert review was run.

## Decision and limits

Do not start the three-seed, two-arm full-cache comparison based only on these five updates. The run is too short to determine whether the policy will learn a useful action. Before spending that budget, the preflight needs a frozen minimum policy-training duration and a numerical definition of “near-zero action” / minimum output effect. The current one-pair result is exploratory and cannot support a quality or generalization claim.

The diagnostic script and JSON/log evidence are committed. Generated PNGs, DAB arrays, and model checkpoints remain local at `D:\2222\formal_mist_her2_spatial_dab_nopalette_mechanism_diagnostics_20261214`; they were not uploaded.

## Uploaded evidence

- [Diagnostic JSON](../../artifacts/ppo_mechanism_screen_20261214/diagnostics.json)
- [Console summary](../../artifacts/ppo_mechanism_screen_20261214/console.log)
- [Policy-on inference log](../../artifacts/ppo_mechanism_screen_20261214/policy_on.log)
- [Policy-off inference log](../../artifacts/ppo_mechanism_screen_20261214/policy_off.log)

SHA-256:
- `diagnostics.json`: `607CC4833F3353AB2FFFD26B884CB434D4797068423068A29A5C023318DB8056`
- `console.log`: `4844880A784AA6A8CD39BA77E8306CAEE32458EBE8334F23B24A5822CA32A2DC`
- `policy_on.log`: `0894712F09E58AE2FE25B617960FD566A523D71B4D880AA60475D7C6C3155E34`
- `policy_off.log`: `94D84EEAF8B80DD4CAA162C18B602429DBB587897136937F2ADC2B0BC1660F74`


## 后续预检规则修订（2026-12-14）

step 5 机制结果仍然有效，但它只有 5/4,642 = 0.00108 个缓存遍历，不能作为 PPO 学习效能门槛。原任务单的“动作接近零则停止三种子训练”未定义数值阈值和最低训练量，现已修正：smoke 只检查工程链路；最低策略筛查训练量是每种子、每训练臂 4,642 个外层训练组（一遍缓存）。因此，**本报告的 step 5 结果应标为“策略效能尚无结论”，不应据此判 PPO 失败或取消后续筛查。**

在新的训练/画质结果产生前，冻结如下诊断规则：动作活跃度 rho = median(RMS(policy mean action)/action_std)，告警线为 rho < 0.01。只有它同时伴随 policy-on 与零动作的配对奖励差不超过 max(1e-5, 3 × A/A reward SD)，且 float RGB、DAB 输出差不超过同 checkpoint 重复推理的 99 百分位误差，才称为“一遍缓存筛查预算内未观察到可测策略作用”。A/A 基线固定同输入和噪声重复推理 5 次。此规则只描述筛查结果，不是 PPO 理论有效/无效判据，不增加训练中的动作屏蔽或拒绝逻辑。1% 告警线以当前单图合成 DAB 干预作局部量级校准；它不是画质改善门槛，也不追溯应用于 step 5。

新的执行规则已写入 [本地 Codex 执行任务](LOCAL_CODEX_QUALITY_PPO_EFFICACY_PREFLIGHT_20261214.md)。本补充只修正判断协议；未改模型、奖励、损失或权重，也未启动训练。

## 诊断代码与本地自检（2026-12-14）

为落实该规则，新增批量诊断脚本 scripts/diagnose_policy_action_mechanism_batch.py：从冻结 JSON pair 清单评估所有图像上的 policy-on、零动作、等范数打乱动作；对前 5 个 pair 各重复 5 次推理，估计 A/A 重复误差；输出逐例 CSV、动作/奖励/输出汇总和有边界的筛查状态。单图脚本现在记录 checkpoint 的实际训练组数及 epoch-equivalent，并明确把五步 checkpoint 标记为 smoke-only，不再硬编码“5 updates”。

数值规则和 manifest 检查封装在 morphoflow_ihc/ppo_preflight.py，新增 CPU 回归测试。虚拟环境中的全套测试为 **168 项通过**；三份相关脚本 py_compile 通过，批量脚本 --help 和 git diff --check 通过。这个环境没有 CUDA（torch.cuda.is_available=False），所以没有启动 CUDA 烟测、三种子筛查或画质评估。此处验证只说明预检工具和 CPU 回归通过；GPU 链路仍需由本地 Codex 在目标 RTX 5070 Ti 上按执行单核验。
