# 本地 Codex 任务：全局 DAB mass 候选正式训练前预检

日期：2026-12-24  
执行位置：用户本地 Windows / RTX 5070 Ti 环境  
目标分支：preflight/global-dab-mass-20261224  
代码基线：feat/tissue-normalized-dab-mass-loss-20261223，开始时 HEAD 应为 ef35a8a98b3a5762a07400b81dd23a9fad95807a  
候选配置：configs/mist_her2_local_depth_global_mass_pilot.json

## 任务边界

只做正式训练前工程预检和最多 100 次 CUDA 联合更新烟测。**不要启动 50 轮训练，不要使用官方测试图像做画质选型，不要上传权重或预测图片。**

如果 GPU 上有其他训练/推理任务，先记录进程和显存；不要并发抢占 GPU。存在会影响测量的任务时，先只完成静态检查和 CPU 回归，在报告中标记 CUDA 项未执行，不要杀掉其他任务。

## 第 1 步：确认代码和配置

1. 确认 checkout 到上述分支和基线 commit；保存 git status --short --branch、HEAD SHA、Python/Torch/CUDA/GPU 信息。
2. 确认候选配置关键值：
   - flow_dab_global_weight=1.0
   - flow_dab_spatial_weight=1.0
   - flow_dab_mass_weight=0.0（禁止旧版全局 mass 与新 tissue-normalized global 项重复计算）
   - nce_weight=1.0、adversarial_weight=1.0
   - flow_space=stain、stain_palette_constraint=false
   - policy_reward_mode=local_depth、policy_counterfactual_estimator=exact、policy_trajectory_mode=full_path_counterfactual
3. 确认启动日志的 effective config 与该 JSON 完全一致；不能只检查传入文件，必须检查解析后的运行配置。
4. 检查本次代码里新增的全局 DAB loss 走到 generator update；全局梯度与局部梯度按当前 anchored update 逻辑分开测量、局部优先；训练日志包含全局 loss、组织掩膜面积差、全局梯度范数和保留比例。若实现或日志字段不符，停止，不做 CUDA 烟测。

## 第 2 步：静态和 CPU 回归

依次运行并保存原始输出：

- 完整测试套件：python -m pytest -q
- 编译：python -m compileall -q morphoflow_ihc scripts tests
- git diff --check
- 所有与正式 MAPS spatial-DAB / global-DAB 配置有关的 validator

测试所需 MIST manifest 如果 sparse checkout 缺失，只能恢复与仓库相同 SHA-256 的已跟踪 manifest；测试完不得把数据缓存、图像、checkpoint 或 manifest 额外复制进提交。

如果有失败，先定位并修复，再从完整测试集重跑。任何未解决失败都判预检不通过。

## 第 3 步：缓存与 GPU 烟测

1. 核对训练缓存索引 manifest hash、4,642 对训练 pair 计数和配置/数据尺度；训练只读官方训练缓存。
2. 使用独立输出目录和新 checkpoint，按候选配置做 **100 次 batch=1 FP32 联合更新**。保留预检日志和实际命令。
3. 记录每个保存日志点的：
   - flow bridge / local DAB / global DAB / PatchNCE / adversarial / critic / PPO loss；
   - global DAB raw gradient norm、anchored retention、local retention、CFM correction cosine；
   - H&E/IHC tissue fraction difference 与 valid fraction；
   - generator/critic skipped updates、nonfinite gradients、PPO KL/rejections；
   - 吞吐、显存分配/预留、CUDA/PyTorch 版本。
4. 验收工程链路：100 次均完成，所有训练损失/被记录梯度有限，generator 和 critic 无跳步及非有限梯度；PPO 状态有限；checkpoint 保存、用项目加载器恢复 Flow/critic/PPO 与优化器状态都成功。
5. 从该 smoke checkpoint 运行一次 native 1024×1024 RGB 推理，确认 shape、dtype、有限值和 PNG 编码。该图仅验证推理链路，不评价画质。
6. 若全局 DAB gradient norm 在全部观测点恒为 0，或全局 valid fraction 恒为 0，判预检不通过并报告样本/掩膜诊断；不要自行调权重绕过。

## 交付

把报告和脱敏摘要放到：

- docs/experiments/GLOBAL_DAB_MASS_LOCAL_PREFLIGHT_20261224.md
- artifacts/global_dab_mass_local_preflight_20261224/summary.json

报告必须包含实际命令、commit、配置哈希、缓存 manifest hash、完整测试结果、CUDA 100 步统计、checkpoint 恢复和 1024 推理检查、未通过项与解释。保留日志但先检查不得含绝对用户目录、凭据或隐私路径；只上传可公开的文本日志/摘要。

提交到本任务分支并推送，复核远端 HEAD 与本地 commit 一致。不要合并到主分支，不要上传模型权重或预测图。最终明确结论为“工程预检通过/未通过”，并注明这**不验证**图像质量、HER2 膜纹理改善、PPO 有效性或系数最优性；也不得据此启动正式 50 轮训练。
