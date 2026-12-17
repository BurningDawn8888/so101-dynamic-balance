# B601 颠球：训练、策略导出与 MuJoCo 验证报告

日期：2026-12-12（America/New_York）

## 结论

完整流程已通过：

```text
Isaac Lab 训练检查点 (.pt)
        ↓ 导出 Actor
ONNX + NPZ
        ↓ 使用真实部署脚本
MuJoCo sim-to-sim 验证
```

本地训练策略在 MuJoCo 标准五球测试中达到 100% 持续 30 秒，每球 89 次触拍，顶点高度 19.8–19.9 cm，与作者策略相当。

## 训练产物

训练运行目录：

```text
C:\PlayBall\rebot-b601-pingpong\logs\rsl_rl\rebot_b601_bounce\2026-12-12_13-11-07
```

最终检查点：

```text
model_1999.pt
```

训练配置：

- 任务：`Rebot-B601-Bounce-v10`
- 并行环境：4096
- PPO 轮次：2000
- 最终平均奖励：66.94
- 最佳平均奖励：68.18
- 最终平均 episode 长度：594.35 / 600 步
- time-out 正常完成：99.60%
- 掉球终止：0.073%
- 飞出终止：0.323%

## 策略导出

Windows PowerShell 命令：

```powershell
cd C:\PlayBall\rebot-b601-pingpong

C:\PlayBall\IsaacLab3\env_isaaclab\Scripts\python.exe `
  tools\export_actor.py `
  logs\rsl_rl\rebot_b601_bounce\2026-12-12_13-11-07\model_1999.pt `
  deploy\policies\bounce_v10_local_it1999
```

输出：

```text
deploy\policies\bounce_v10_local_it1999.pt
deploy\policies\bounce_v10_local_it1999.onnx
deploy\policies\bounce_v10_local_it1999.npz
```

- `.pt`：完整训练检查点副本，可继续训练。
- `.onnx`：只有 Actor，用于通用推理和 Isaac Lab Viewer。
- `.npz`：只有 Actor 的 NumPy 权重，用于 MuJoCo 和真机部署代码。

导出一致性检查：

```text
网络层：[(256, 24), (128, 256), (64, 128), (6, 64)]
NumPy 与 ONNX Runtime 最大输出误差：4.77e-06
```

## Isaac Lab 可视化推理

Windows PowerShell：

```powershell
powershell -ExecutionPolicy Bypass -File C:\PlayBall\run_bounce_viewer.ps1
```

该脚本加载导出的 ONNX，在 16 个新仿真环境中实时推理；不是录像回放。

## MuJoCo 验证命令

Windows PowerShell 中执行：

```powershell
wsl -d Ubuntu-24.04 -- bash -lc 'cd /mnt/c/PlayBall/rebot-b601-pingpong && PYTHONPATH=source:external/ReBot_Arm_DigitalTwin_RS /home/ted88/venvs/rebot-level1/bin/python real/deploy_bounce.py --backend mujoco --policy deploy/policies/bounce_v10_local_it1999.npz --yes'
```

该命令明确使用 `--backend mujoco`，不会连接真实机械臂。

## 本地策略 MuJoCo 结果

| 球 | 初始落球高度 | 持续时间 | 触拍次数 | 顶点高度 |
|---:|---:|---:|---:|---:|
| 1 | 22 cm | 30.0 s | 89 | 19.8 ± 0.5 cm |
| 2 | 38 cm | 30.0 s | 89 | 19.9 ± 0.4 cm |
| 3 | 38 cm | 30.0 s | 89 | 19.9 ± 0.4 cm |
| 4 | 16 cm | 30.0 s | 89 | 19.8 ± 0.4 cm |
| 5 | 29 cm | 30.0 s | 89 | 19.8 ± 0.5 cm |

汇总：

- 持续 30 秒：5/5，100%
- 平均持续时间：30.0 s
- 平均触拍：89.0 次/球
- 顶点范围：19.8–19.9 cm
- 进程退出码：0

CSV 日志：

```text
C:\PlayBall\rebot-b601-pingpong\logs\bounce\bounce_mujoco_run_20261212_201311.csv
```

## 与作者策略比较

| 指标 | 作者策略 | 本地训练策略 |
|---|---:|---:|
| 完整持续 30 秒 | 5/5 | 5/5 |
| 每球触拍次数 | 89 | 89 |
| 顶点高度 | 19.6–19.8 cm | 19.8–19.9 cm |
| 目标高度 | 约 20 cm | 约 20 cm |

两者都达到标准测试上限。本地策略的顶点略高约 1–2 mm，仍处于测试波动和策略目标范围内。

## 这一步证明了什么

1. Isaac Lab 中训练出的策略没有依赖训练框架才能运行。
2. Actor 可以从 RSL-RL 检查点正确分离。
3. ONNX 和 NumPy 推理结果一致。
4. 相同 Actor 能在 Isaac Lab 与 MuJoCo 两个不同物理引擎中工作。
5. 项目的训练观测、动作处理与部署端 `policy_io.py` 保持一致。

这就是项目中从训练到部署前验证的完整 sim-to-sim 路径。
