# SO-101 Dynamic Ball Balancing

Simulation-to-real reinforcement-learning research for a low-cost SO-101 arm carrying a rimmed cardboard tray. The policy controls J4/J5 to recover a moving ball toward the center while balancing braking, waiting, and movement expenditure.

**Research status:** simulation improvements are documented, but reliable hardware dynamic balancing has not been established. The archive retains negative results, repeated crossings, stress-condition regressions, and off-center settling. A centered screenshot is not a success criterion.

## Papers and visual evidence

- [English paper — PDF](output/paper_so101_20261216/english/SO101_dynamic_balance_paper_English_v9.pdf)
- [English paper — Word](output/paper_so101_20261216/english/SO101_dynamic_balance_paper_English_v9.docx)
- [中文论文 — PDF](output/paper_so101_20261216/SO101_dynamic_balance_paper_illustrated_v9.pdf)
- [中文论文 — Word](output/paper_so101_20261216/SO101_dynamic_balance_paper_illustrated_v9.docx)
- [Nominal archived evaluation replay](output/paper_so101_20261216/V12_nominal_replay_30s.mp4)
- [Stress archived evaluation replay](output/paper_so101_20261216/V12_stress_replay_30s.mp4)
- [Original hardware video](docs/paper_inputs/play.mp4)

![Sixteen archived evaluation scenes](output/paper_so101_20261216/figures/25_isaac_grid16.png)

These are sixteen different archived evaluation scenes at t=0.50 s, rendered using the accepted model. This montage is not a historical training recording or new evaluation data.

## Project map

| Area | Location |
|---|---|
| Objective and development plan | [SO101_SIM2REAL_PLAN.md](SO101_SIM2REAL_PLAN.md) |
| Accepted pose and geometry | [docs/so101_ab/accepted_static_20261216](docs/so101_ab/accepted_static_20261216/) |
| Simulation tasks and rewards | [source/rebot_lab/tasks](source/rebot_lab/tasks/) |
| Hardware control and unified interface | [real/](real/) |
| Training and evaluation entry points | [scripts/](scripts/) |
| Analysis and geometry tools | [tools/](tools/) |
| Checkpoints, configurations, hardware logs | [logs/](logs/) |
| Evaluation records and reports | [output/](output/) |
| Exact archive scope | [ARCHIVE_CONTENTS.md](ARCHIVE_CONTENTS.md) |

## Environment and replay

The development machine used Windows, Isaac Lab 3.0, and a separate LeRobot hardware environment. Installed environments are not included. Preserve saved training configurations when reproducing an experiment; see the paper appendix and [upstream setup documentation](README_UPSTREAM.md) for the inherited project.

With Isaac Lab installed at the original location, a read-only archived replay can be launched from the repository root:

```powershell
& C:/PlayBall/IsaacLab3/isaaclab.bat -p scripts/replay_so101_recorded_usd.py --frames output/soft_recovery_v12_eval/sampled_gate/nominal/frames.jsonl --label "V12 archived evaluation" --samples-only --visualizer kit --view perspective
```

This replays recorded states without retraining or commanding hardware. Adjust the Isaac Lab launcher path for another machine. `replay_soft_recovery_v12.ps1` provides nominal/stress and camera-view selections.

The final V12 checkpoint is `logs/rsl_rl/so101_soft_recovery_v12/2026-12-16_18-10-06_soft_slew_physical_effort/model_399.pt`. The accepted pose and local coordinate mapping must not be replaced with raw encoder angles. Hardware launchers and calibration files are device-specific; no hardware process starts automatically when this repository is cloned.

## 中文说明

本项目目标是扰动后的动态恢复，而不是托盘绝对水平或小数角度精确回位。仓库保存从几何与零位核查、夹爪接触修复、实机响应辨识，到等待门、软限速、训练评估和 30 秒控制加 15 秒只读尾段的全过程。中英文论文、源代码、模型、原始记录和回放材料均在上述目录中。

## Provenance and licenses

Derived from [Yakamoz-27/rebot-b601-pingpong](https://github.com/Yakamoz-27/rebot-b601-pingpong), retaining its Git history, [original README](README_UPSTREAM.md), [LICENSE](LICENSE), and [NOTICE](NOTICE). The original B601 hardware instructions must not be mistaken for SO-101 joint conventions.

The SO101 simulation subtree comes from [TheRobotStudio/SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100); its [license](external/SO-ARM100/LICENSE) and [snapshot provenance](docs/third_party_snapshot.json) are retained. Local changes include the cardboard-paddle URDF and separately documented derived collision assets. Original upstream licensing notices remain applicable; this archive does not relicense third-party assets.
