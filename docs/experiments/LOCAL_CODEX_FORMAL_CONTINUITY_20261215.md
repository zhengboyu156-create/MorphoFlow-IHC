# 正式训练继续运行

请本地 Codex 核对并保持现有 MIST-HER2 正式训练运行，记录当前进度。用户已授权继续原来的正式训练。

## 核查

- 先查看进程、日志和 checkpoint。上次归档 [98b3635](https://github.com/zhengboyu156-create/MorphoFlow-IHC/commit/98b3635f4a6a47f0930e4076fdf86a758a174250) 记录正式任务从 step 66,500 恢复，PID 41484。PID 可能已经变化，需核实进程命令与日志。
- 如原任务仍在运行，保持运行，记录最近安全 checkpoint、步数、epoch、错误日志和 GPU 状态。不要启动第二个任务。
- 如任务已完成，核对 232,100 次更新及最终 checkpoint，记录结果。
- 如任务已退出，先查明原因并验证最新完整 checkpoint、配置及缓存哈希和优化器状态。确认无同一任务进程后，按原设置从最新有效 checkpoint 恢复。若有损坏或配置不一致，保留现场并报告。

## 锁定设置

原启动记录见 [033bcf8](https://github.com/zhengboyu156-create/MorphoFlow-IHC/blob/033bcf8dfc4c7b5107b64f3084634e25d2d9d91e/docs/experiments/FORMAL_MIST_HER2_SPATIAL_DAB_SEED1234_LAUNCH_20261215.md)。正式配置为 mist_her2_spatial_dab.json，seed 1234，FP32，batch 1，workers 4，retain-flow-activations 2，50 轮。保持原代码、配置、数据、学习率日程及输出目录。恢复时使用原命令并指定经核验的最新 checkpoint，避免覆盖唯一有效快照。

本轮不切换到均匀采样或敏感度方案。测速权重不能用于正式续训。

## 回传

把核查时间、运行状态、最新已确认步数、配置及 checkpoint 哈希、必要的去标识日志摘要写入独立结果分支。未接触本地机器的远程环境无法确认进程是否仍然运行。
