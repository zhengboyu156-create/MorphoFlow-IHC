# Global DAB mass: 本地工程预检报告

## 结论

**工程预检通过。** 最新任务分支代码经修正后完成 347 项测试、静态检查、100 次 FP32 CUDA 联合更新、checkpoint/优化器恢复和一次训练集原生尺寸推理。没有启动 50 轮正式训练。

本预检只验证工程链路。它不证明生成图质量、HER2 膜纹理改善、PPO 有效，也不证明系数最优。

## 代码与配置

- 任务分支：`preflight/global-dab-mass-20261224`
- 任务提交：`2bea9d7f97f1e2f711bbeda3e41a8ab38210ac87`
- 预检修正代码提交：`9395df0ea5fb15e1030c8105e56ad7042252ac3e`
- 候选配置：`configs/mist_her2_local_depth_global_mass_pilot.json`
- 候选 JSON SHA-256：`3caa406910c6f0b27ffdf49129799bd9d8c6b9cbaa66a776591ab9338e1dca2b`
- 运行时 effective config 与候选 JSON 解析结果逐字段一致，effective config SHA-256：`e7fcebeeb55fc38875cb9cc42978d684b982765a80dec9f2df04581964240e9a`
- 关键值：global DAB=1.0，spatial DAB=1.0，legacy mass=0，PatchNCE=1.0，adversarial=1.0，stain space，palette projection 关闭；PPO 使用 exact/full-path/local-depth。
- 训练缓存 index SHA-256：`6819928e5488259264fbf99ac99169f1204aa1bbbcf81dd7e7c35387c763187e`；format 4，4,642 对。
- 环境：Python 3.12.4、PyTorch 2.7.1+cu128、CUDA 12.8、RTX 5070 Ti。

## 第一次发现并修正的日志缺项

初查发现全局 loss 已进入生成器，但日志只写了组织占比和 CFM 点积，没有直接写掩膜面积差、梯度保留比例和 CFM 校正余弦。已在 `9395df0` 补充：

- H&E/IHC tissue fraction 绝对差；
- global/local 梯度 raw 与 retained norm 的保留比例；
- CFM 与最终 correction 的 cosine；
- 配套全局 DAB 回归断言。

## 回归和配置检查

- `python -m pytest -q`：**347 passed**。
- `python -m compileall -q morphoflow_ihc scripts tests`：通过。
- `git diff --check`：通过。
- 正式 spatial-DAB-palette 与 stain 配置 validator：均通过。
- 候选 JSON 经 `read_config` 检查，所有任务要求的候选字段通过；测试也覆盖候选启用 global mass 的配置。
- no-palette formal spatial-DAB validator 对该候选报 profile mismatch，因为它强制另一套正式配置（不同 flow objective/reward/权重）。它不是该 pilot 的专用 validator；候选身份另由 effective-config 比对和测试核验。

## CUDA 100 次 smoke

实际命令（本公开报告将本地绝对目录替换为占位符）：

```text
python -m morphoflow_ihc train-joint --config configs/mist_her2_local_depth_global_mass_pilot.json --cache <verified-cache> --output <new-smoke-dir>/smoke100.pt --device cuda --amp fp32 --batch 1 --workers 4 --seed 1234 --epochs 50 --groups 100 --no-time-limit --save-every 25 --retain-flow-activations 2
```

100/100 更新完成。日志写入 5 个诊断点（1、25、50、75、100）：global loss、组织 fraction difference、global raw/retained gradient、local retention 和 CFM correction cosine 均有限；valid fraction 每个记录点均为 1.0。global gradient norm 在 5 个记录点均非零，范围 0.752–8.634；global retention fraction 为 0.0050–0.1593（均值 0.0920），local retention fraction 为 0.0006–0.0453（均值 0.0222）。因此没有触发“全程 global gradient 为零”失败条件，但全局梯度被 anchored budget 保留的比例较低，应把它作为后续效能评估的关注项；本 smoke 不据此调权重。

100 次 PPO 组更新中，96 组有信号，policy optimizer 记录 200 次接受 pass；KL rollback 为 0。Generator/critic skipped update 与 nonfinite gradient 均为 0。

## Checkpoint 与推理

checkpoint 恢复使用项目 `open_checkpoint`：stage `rl`、step 100；Flow optimizer 235 个状态条目、critic optimizer 13 个、PPO optimizer 6 个均加载成功，策略存在。

从训练划分取一张 H&E（不使用测试图做画质判断）运行 native 1024 推理。输出为 `(1024,1024,3)` uint8，有限值检查通过，PNG 签名有效。该图只检查推理链路，未用于评画质，也未上传。

## 公开交付

- `artifacts/global_dab_mass_local_preflight_20261224/summary.json`：脱敏机器摘要
- `smoke100_diagnostics_sanitized.jsonl`：脱敏 5 点日志字段
- `effective_config.json`：启动时有效配置
- `preflight_commands_redacted.txt`：命令（本机绝对路径已替换）

原始控制台日志、checkpoint、推理 PNG 均留在本机预检目录，没有上传。
