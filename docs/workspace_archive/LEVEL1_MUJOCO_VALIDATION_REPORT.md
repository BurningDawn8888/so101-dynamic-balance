# Level 1：MuJoCo 仿真验证报告

验证日期：2026-12-10（America/New_York）

## 结论

Level 1 验收通过。板球平衡、20 cm 落球平衡、连续颠球和高吊球回击四项 headless MuJoCo 测试均正常退出，Demo 退出码全部为 0。没有运行 viewer、没有使用真实后端、没有访问真实机械臂，项目 tracked 源码保持干净。

完整运行日志位于：`C:\PlayBall\rebot-b601-pingpong\logs\validation`

## 验证环境

- Ubuntu 24.04.5 LTS / WSL2
- Python 3.11.18
- MuJoCo 3.3.7
- NumPy 2.4.6
- PyYAML 6.0.4
- OpenCV 5.1.0.95
- B601 MuJoCo 模型：`nq=13, nv=12, nu=6, nbody=13`

## 1. 板球平衡

测试条件：随机初始位置，3 局，headless。

| 局 | 是否保持 | 稳定时间 | 末 1 秒平均偏移 |
|---:|:---:|---:|---:|
| 1 | 是 | 0.70 s | 1.0 mm |
| 2 | 是 | 0.00 s | 0.6 mm |
| 3 | 是 | 0.46 s | 0.6 mm |

汇总：

- 成功率：3/3，100%
- 中位稳定时间：0.46 s
- 中位末段偏移：0.6 mm
- Demo 耗时：约 5.59 s
- Demo 退出码：0

说明：第一次运行后的元数据包装命令因 PowerShell 变量展开返回 1，但 Demo 本体、日志和 CSV 均完整，仿真结果不受影响。后续元数据包装已修正。

## 2. 20 cm 落球平衡

测试条件：`--sim-drop-height 0.2`，3 局，headless。

| 局 | 是否保持 | 稳定时间 | 末 1 秒平均偏移 |
|---:|:---:|---:|---:|
| 1 | 是 | 0.72 s | 0.6 mm |
| 2 | 是 | 1.10 s | 0.7 mm |
| 3 | 是 | 0.70 s | 1.0 mm |

汇总：

- 成功率：3/3，100%
- 中位稳定时间：0.72 s
- 中位末段偏移：0.7 mm
- Demo 耗时：约 5.95 s
- Demo 退出码：0

## 3. 连续颠球

策略：`deploy/policies/bounce_v10_it7996.npz`

| 球 | 持续时间 | 触拍次数 | 顶点高度 |
|---:|---:|---:|---:|
| 1 | 30 s | 89 | 19.8 ± 0.5 cm |
| 2 | 30 s | 89 | 19.6 ± 0.5 cm |
| 3 | 30 s | 89 | 19.7 ± 0.6 cm |
| 4 | 30 s | 89 | 19.6 ± 0.5 cm |
| 5 | 30 s | 89 | 19.8 ± 0.5 cm |

汇总：

- 完整持续 30 秒：5/5，100%
- 每球触拍：89 次
- 顶点范围：19.6–19.8 cm
- 与项目约 20 cm 的目标高度一致
- Demo 实际计算耗时：约 18.44 s
- Demo 退出码：0

## 4. 高吊球回击

策略：`deploy/policies/return_lob_v4_explore_it4500.npz`

仿真使用 `config/calib_example/cams_to_base.json` 的示例相机外参。源文件与复制后的文件 SHA-256 相同，确认没有内容变化。该文件只用于 MuJoCo，不代表真机标定。

总体结果：

- 总来球：10
- 总命中率：60%
- `score > 0.5` 的有效返回率：30%
- 平均 score：0.29

按 v4 有效击球流程统计：

- 实际进入 play 流程：8 球
- 命中率：75%
- 有效返回率：38%
- 平均 score：0.36
- 因击球区条件跳过：25%

安全与约束：

- motion-zone abort：0
- safety stop：0
- step wall target：1
- Demo 耗时：约 6.38 s
- Demo 退出码：0

逐球摘要：

| 球 | 结果 |
|---:|---|
| 1 | 命中，score 0 |
| 2 | 击球区条件跳过 |
| 3 | 命中，score 0.78 |
| 4 | 命中，score 0.91 |
| 5 | 命中，score 0 |
| 6 | 未检测到球 |
| 7 | 区域外/跳过并 miss |
| 8 | 命中，score 0.35 |
| 9 | 区域外但命中，score 0.88 |
| 10 | camera lost / miss |

该 Demo 在原项目中本身标为 WIP。本次结果证明策略、相机视野模拟、击球区判断和安全约束流程能够完整运行；不能把 75% 的“命中率”理解为 75% 的高质量回球率。

## 日志与产物

验证日志：

- `logs/validation/01_balance.log`
- `logs/validation/01_balance.meta`
- `logs/validation/02_balance_drop.log`
- `logs/validation/02_balance_drop.meta`
- `logs/validation/03_bounce.log`
- `logs/validation/03_bounce.meta`
- `logs/validation/04_return.log`
- `logs/validation/04_return.meta`
- `logs/validation/04_return_calibration.sha256`

各 Demo 还在 `logs/balance`、`logs/bounce` 和 `logs/return` 下生成了 CSV。

## 安全与源码状态

- 所有运行均为 `--backend mujoco --yes`。
- 没有运行 `--backend real`。
- 没有 viewer 或 GUI 操作。
- 没有访问 CAN、COM 端口或机械臂。
- 主仓库 tracked 文件无修改。

## Level 1 验收判断

| 验收项 | 结果 |
|---|---|
| 板球平衡正常运行 | 通过 |
| 20 cm 落球后恢复平衡 | 通过 |
| 作者颠球策略持续运行 | 通过 |
| 颠球高度接近 20 cm | 通过 |
| 回击策略和安全流程正常运行 | 通过 |
| 所有 Demo 无 traceback、退出码 0 | 通过 |
| 未触碰真机 | 通过 |

**最终判断：Level 1 完整通过，可以进入 Level 2 安装前准备。**
