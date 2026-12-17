# SO-101 最小 Reach 环境实施报告

日期：2026-12-13

## 完成状态

SO-101 的独立位置-only reach 环境已建立，并通过 64 环境 smoke test 与 1024 环境短训练。所有测试均为仿真，没有打开 COM24。

## 环境接口

- Task：`Rebot-SO101-Reach-v0`
- Play task：`Rebot-SO101-Reach-Play-v0`
- 动作：5 维，顺序为 `shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll`
- 夹爪：不在 action 中，由独立 PD 保持零位
- 观测：18 维 = 5 joint position + 5 joint velocity + 3 target position + 5 last action
- 物理频率：120 Hz
- 策略频率：30 Hz
- episode：6 s
- target resample：2 s
- safe joint range：URDF 量程中间 70%
- self-collision：关闭
- domain randomization / delay / observation noise：第一版全部关闭

## 工作区采样

使用纯 NumPy URDF FK、seed 101、50,000 个关节样本得到：

- X：0.259746–0.329746 m
- Y：−0.045–0.045 m
- Z：0.211769–0.281769 m
- 1,000 个均匀目标中，99.3% 在 15 mm 内有采样 FK 点
- nearest-distance P95：12.35 mm

该结果只证明 FK 可达密度，不包含自碰撞或桌面碰撞证明。

## Smoke test

命令规模：64 env × 2 iterations。

- action shape：5
- observation shape：18
- Actor：18 → 128 → 128 → 5
- Critic：18 → 128 → 128 → 1
- 无 NaN、无 shape error、无关节解析错误
- 训练正常完成并退出

## 1024 环境短训练

- Run：`logs/rsl_rl/so101_reach_minimal/2026-12-13_10-19-20`
- 迭代：20
- 总 samples：491,520
- 训练时间：11.34 s（不含启动）
- 吞吐：末轮约 52,681 steps/s
- mean reward：约 −0.09 → 2.16
- mean position error：约 0.1600 m → 0.0399 m
- checkpoint：`model_19.pt`
- 无 NaN，loss 正常

这说明环境具有学习性，但 20 iterations 只属于短训练；约 4 cm 的平均误差尚未达到正式验收目标。

## 文件

- `source/rebot_lab/so101_spec.py`
- `source/rebot_lab/tasks/so101_reach/so101_reach_env_cfg.py`
- `source/rebot_lab/tasks/so101_reach/agents/rsl_rl_ppo_cfg.py`
- `tools/so101_workspace.py`
- `C:\PlayBall\run_so101_reach_demo.ps1`

## 查看短训练策略

```powershell
powershell -ExecutionPolicy Bypass -File C:\PlayBall\run_so101_reach_demo.ps1
```

## 下一步

## 500 轮正式训练

- Run：`logs/rsl_rl/so101_reach_minimal/2026-12-13_10-27-02`
- 环境数：1024
- 迭代：500
- 总环境步：12,288,000
- 训练主体时间：250.69 s
- 最终 mean reward：14.22
- 最终训练批次 mean position error：0.0032 m（约 3.2 mm）
- 最终 action std：0.09
- checkpoint：`model_499.pt`
- 中间 checkpoint：每 50 iterations 保存
- 结果：无 NaN、无训练中断，正常退出

训练批次指标已明显通过 2 cm 学习性门槛。下一步仍应在独立固定目标集上统计成功率、中位误差和 P95，并进行可视化回放。该仿真 checkpoint 尚未包含真实电机参数、延迟、噪声和碰撞约束，不能直接部署到真实 SO-101。

## 独立固定目标集评估

- checkpoint：`model_499.pt`
- 随机种子：20261213（与训练 seed 不同）
- 固定目标数：1024
- 每目标评估时间：4 s
- 评估期间 target resampling：关闭
- 策略：确定性 actor mean

结果：

- final mean：2.613 mm
- final median：2.441 mm
- final P95：4.825 mm
- final max：7.369 mm
- 成功率 `<5 mm`：95.90%
- 成功率 `<10 mm`：100.00%
- 成功率 `<20 mm`：100.00%
- 最后 1 秒平均 P95：4.825 mm
- target drift：0
- gripper 最大绝对偏移：0.002945 rad

该策略通过原方案的 `<2 cm` 成功率目标；在当前确定性仿真模型中，所有 1024 个固定目标均小于 1 cm。

评估脚本：`scripts/eval_so101_reach.py`。

## 策略导出

- `deploy/policies/so101_reach_minimal_it499.pt`
- `deploy/policies/so101_reach_minimal_it499.onnx`
- `deploy/policies/so101_reach_minimal_it499.npz`
- ONNX 与 NumPy actor 最大输出差：`9.54e-06`

这些文件只完成了仿真策略格式导出，不代表已获准或已准备好控制实机。
