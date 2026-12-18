# 联合训练日志同步优化

Flow 局部 DAB 诊断和生成器损失改为先保留脱离计算图的标量，在更新后合并传回 CPU。完整轨迹 PPO 的日志汇总也使用一次合并传输。有限性检查、梯度裁剪、KL 回溯及优化器更新逻辑保持原样。

这项优化减少日志导致的 CUDA 同步。U-Net 调用次数、双向配准、反事实采样、损失公式均保持原样。其他安全检查仍可能同步 GPU。当前环境只有 CPU，无法给出 GPU 吞吐收益。

## 验证

265 项 CPU 测试通过，编译和差异检查通过。新增测试用固定随机种子比较原始和延迟诊断的损失、梯度和日志值。GPU 上请用原配置及同一启动参数，交替进行预热后的 100 次联合更新，比较总耗时、显存及跳步情况。使用独立输出目录，避免覆盖正式训练。最终画质仍需训练后评估。

```powershell
python -m morphoflow_ihc train-joint --device cuda --cache "D:\\PATH_TO_CACHE" --config configs/mist_her2_contour_pilot.json --output "D:\\NEW_SYNC_PREFLIGHT\\joint.pt" --maps-protocol --epochs 50 --groups 100 --seed 1234 --batch 1 --amp fp32 --workers 4 --retain-flow-activations 2 --save-every 20 --no-time-limit
```
