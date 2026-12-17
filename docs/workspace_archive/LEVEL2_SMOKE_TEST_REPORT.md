# Level 2：Isaac Lab smoke test 报告

验证日期：2026-12-12（America/New_York）

## 结论

Level 2 最小 smoke test 完整通过：Isaac Sim 能启动，B601-RS 资产、质量、关节与正运动学检查通过，64 个并行环境的 PPO 训练成功完成 2 轮并保存检查点。没有启动完整训练，也没有连接真实机械臂。

## 1. Isaac Sim 空场景启动

结果：通过。

关键输出：

```text
[ISAACLAB] KitLauncher initialization complete
[INFO]: Setup complete...
```

空场景脚本会持续运行，因此在确认初始化完成后使用 Ctrl+C 主动停止。该停止产生的非零退出状态属于人工终止，不是启动失败。

说明：Isaac Lab 3.0 当前接口不接受旧版 `--headless` 参数；无 `--visualizer` 时默认使用无可视化模式。首次带 `--headless` 的参数解析失败发生在模拟器启动前，没有改变环境。

## 2. B601-RS 资产与 FK 检查

结果：`PASS`，进程退出码 0。

| 检查项 | 结果 |
|---|---|
| 关节顺序 | `joint1`–`joint6`，通过 |
| 关节限位 | 与 `spec.REACH.JOINT_LIMITS` 一致 |
| 仿真总质量 | 6.5503 kg |
| SDK URDF 总质量 | 6.5503 kg |
| 随机姿态数量 | 50 |
| 最大位置误差 | 0.00 mm |
| 最大姿态误差 | 0.05° |
| GPU | RTX 5090，32 GiB，`sm_120` |

检查证明 Isaac Lab 中的 B601-RS 与项目 SDK URDF 在关节、质量和运动学上保持一致。

## 3. PPO 训练 smoke test

配置：

```text
Task: Rebot-B601-Bounce-v10
Environments: 64
Iterations: 2
Device: cuda:0
Physics: Isaac Sim PhysX
Visualizer: none
```

运行结果：

| 指标 | Iteration 0 | Iteration 1 |
|---|---:|---:|
| 总步数 | 1,536 | 3,072 |
| Steps/s | 1,165 | 1,431 |
| Collection time | 1.145 s | 0.982 s |
| Learning time | 0.173 s | 0.092 s |
| Iteration time | 1.32 s | 1.07 s |
| Mean reward | -1.75 | -1.63 |
| Mean episode length | 15.85 | 22.34 |

汇总：

- 训练本体耗时：2.91 s
- 包含 Isaac Sim 启动、场景和资产加载的总耗时：22.06 s
- 启动准备时间：约 14.4 s
- 最终退出码：0
- CUDA OOM：无
- NaN：无
- 资产加载错误：无
- 安全停止/真机调用：无

两轮训练的 reward 数值只用于确认训练链路工作，不足以评价策略质量。

## 输出目录

```text
C:\PlayBall\rebot-b601-pingpong\logs\rsl_rl\rebot_b601_bounce\2026-12-12_12-57-50
```

主要产物：

- `model_0.pt`
- `model_1.pt`
- TensorBoard event 文件
- `run.json`
- `params/agent.yaml`
- `params/env.yaml`
- `git/IsaacLab3.diff`

## 已观察到的非阻断警告

- `omni.materialx.libs` 未启用提示
- `carb::ujitso::IFactory` 接口版本提示
- Warp 模块已存在提示
- URDF 导入阶段 stiffness/damping 不在源 joint 中的提示
- viewer 配置字段弃用提示

这些警告没有阻止资产构建、FK 检查或训练，三个验证进程均按预期完成。

## 源码与边界

- `rebot-b601-pingpong` tracked 文件保持干净。
- 唯一既有未跟踪项仍为 `.conda-level1/`。
- 没有修改 Isaac Lab 或项目业务源码。
- 没有运行 `--backend real`。
- 没有访问机械臂、CAN、串口或摄像头。

## 完整训练预估

项目作者记录 RTX 5080 的 3000 轮颠球训练约 27 分钟。本机 RTX 5090 的 64 环境 smoke test 已证明 CUDA/PhysX/PPO 链路正常，但 64 环境吞吐不能直接线性外推到正式的 4096 环境。

正式 2000 轮预计约 15–25 分钟；应以完整训练前几十轮的实际 ETA 为准。

## 下一检查点

下一步为正式颠球训练：

```text
Rebot-B601-Bounce-v10
4096 environments
2000 iterations
```

训练完成后导出 `.npz` / `.onnx`，再回到 Level 1 MuJoCo 与作者策略比较。开始完整训练前需用户明确批准。
