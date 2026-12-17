# 仅仿真重力前馈对照

用户已授权处理仿真驱动并在问题解决、检查通过后训练。本改动保留已验收实际姿态与原 PD 增益/力矩限值，新增显式模型重力前馈，作为理想执行器仿真基线。它不是由实机日志辨识出的驱动模型，不能证明可直接部署。

最初对照实现：`source/rebot_lab/so101_sim_drive.py::apply_gravity_feedforward(robot)`，每个物理步在 `write_data_to_sim()` 前调用。Isaac Lab 本机 API 将 `gravity_compensation_forces` 定义为动力学方程 `M qdd + C + g = tau` 的 `g(q)`，因此直接施加该值抵消模型重力负载。前馈按原力矩范围裁剪，但单独保留原隐式驱动限值不能保证二者相加后的总限值。没有硬写实际关节状态来伪装保持。最终候选是下文已验证的 `budgeted_gravity_ff`。

J1–J3 与 J6 保持已验收参考目标，仍具有物理自由度；J4/J5 接收独立局部动作。该分工不扩大动作空间，原 ±5°、2°/s 约束不变。全关节前馈补偿模型自重，球接触力、非模型摩擦和真实舵机迟滞不在补偿保证范围内。

## 验证命令

```
C:\PlayBall\IsaacLab3\isaaclab.bat -p scripts\check_so101_physics_baseline.py --gravity on --drive gravity_ff --visualizer none
```

原对照仍可通过 `--drive baseline` 重现，未修改冻结基准或哈希资产。可用 `--gravity off --drive gravity_ff` 核对零重力路径。

日志新增每帧前馈值、前馈裁剪步数、基座世界位置/旋转及相对首样本漂移。验收需检查：实际 q 的 FK 一致性、保持姿态误差相较原对照改善、双腕正负跟踪和回程、固定关节漂移、力矩裁剪、根刚体世界漂移。有限通过阈值只是仿真诊断标准，不是实机精度。

## 已运行结果

主 agent 已运行 `logs/validation/so101_physics_on_gravity_ff_20261216_105129/summary.json`：12 秒、130 个记录帧；有重力保持参考角误差在记录精度下为 0，基座世界位姿漂移为 0，前馈裁剪步数为 0。实际 q 对应 FK 最大位置误差 0.000180 mm、旋转误差 0.032225°。这证明当前模型重力补偿消除了原保持漂移，不证明真实执行器已识别。

自碰撞关闭及固定托盘安装假设不因前馈成功而获得验证；动态球环境的碰撞与执行器误差范围仍需独立检查。

## 总力矩限制语义复核与训练记录要求

**更正：保留原 solver 限值配置，不等于已验证 PD 与外加 FF 的总和受同一个 3 N·m 上限。** 本机 `isaaclab/actuators/actuator_pd.py` 的 `ImplicitActuator.compute` 明确说明 `computed_effort/applied_effort` 是近似遥测，可能不同于求解器实际力矩；函数把原始 control_action 原样返回。对 `applied_effort` 的裁剪只是遥测裁剪，不能用它证明实际总力矩受限。PhysX 实现把 joint limit 写入 `set_dof_max_forces`，目前尚未独立验证它是否同时约束外加 FF。

因此最初“总力矩限制继续生效”的说法已更正，不能作为总力矩已核验结论。零 FF 裁剪次数也只说明 FF 本身未达限。

训练诊断至少记录每关节目标/实际 q、速度目标/反馈、原始 g(q)、裁剪后 FF、`Kp*(q_target-q)+Kd*(qd_target-qd)+FF` 的未裁剪估计和超限计数，并标明 estimate。若记录 solver 实际 actuation force，必须确认该字段包含驱动与外加力矩，而非约束反力或近似 telemetry。

严格总力矩对照现已实现为 `explicit_pd_ff`：保留相同 Kp/Kd，对完整力矩和进行一次裁剪，关闭 solver 内部 PD，避免双重驱动。它改变数值积分方式，必须重新检查保持和运动，不能直接沿用 implicit 的通过结论。

配置入口 `configure_explicit_pd(robot_cfg)` 须在构建 articulation 前调用；每物理步调用 `apply_explicit_pd_feedforward(robot, target, velocity_target=None)`，返回原始总力矩、裁剪后总力矩与超限标记。默认速度目标0，与原对照一致。日志分开记录 `raw_total_pd_ff_nm` 与 `clipped_total_pd_ff_nm`，不将其称作纯重力项。

显式历史对照可用 `--drive explicit_pd_ff --physics-hz 120` 重现。没有修改已验收实际姿态、原模型增益数值或哈希资产；该方案的失败结论如下。

## 显式方案拒绝与稳定性修正

120 Hz 显式方案在 `so101_physics_on_explicit_pd_ff_20261216_105416` 出现约 114.59°/s 速度和明显振荡。即使保持角度误差小于2°也不能通过。暂停该方案训练，不盲目用240 Hz试错。上述待运行240 Hz计划已撤回。

核查脚本已改为每个物理步统计速度，要求此1°/s诊断轨迹的全程速度≤5°/s、静稳保持段速度≤1°/s、各保持末1秒峰峰变化≤0.5°，与FK和姿态保持条件共同判定。阈值只服务数值稳定性检查，不是硬件规格。

最终候选 `budgeted_gravity_ff` 保留稳定的隐式PD，用原力矩限减去当步FF绝对值作为solver驱动预算；调用本机已核查的 `write_joint_effort_limit_to_sim_index`，其内部写入 `set_dof_max_forces`。接口为 `apply_budgeted_gravity_feedforward(robot)`，返回FF、FF裁剪标记和驱动预算。不得在此模式前调用关闭隐式PD的配置函数。

## 最终候选的预算与验证结果

对每个关节、每个环境、每个物理步，令原限值为 L（J1–J5 为 3 N·m，J6 为 1 N·m），前馈 f=clip(g,−L,L)，隐式驱动预算 b=max(0,L−|f|)。若后端驱动满足 |τ_drive|≤b，则 |τ_drive+f|≤b+|f|≤L。预算是保守的：即使驱动与重力项相互抵消，也不额外借用余量。它限制的是执行器施力，不限制接触冲量或约束反力。

主 agent 已运行 `logs/validation/so101_physics_on_budgeted_gravity_ff_20261216_105540/summary.json`：120 Hz、12 秒、130 个记录帧，通过 FK、保持及新增稳定性判定。

| 指标 | 结果 |
|---|---:|
| 全物理步最大关节速度 | 0.946715°/s |
| 静稳保持段最大速度 | 0.001968°/s |
| 静稳保持段关节峰峰变化 | 记录精度下 0° |
| 保持参考最大角度误差 | 记录精度下 0° |
| 基座世界位置 / 旋转漂移 | 0 mm / 0° |
| 实际 q 的 FK 最大误差 | 0.000180 mm / 0.032225° |
| 前馈裁剪步数 | 0 |

主 agent 另外报告独立带球任务的 8 环境、20 秒保持测试通过，最大实际关节速度约 0.659°/s。该项是带球保持检查，不能代替策略动作全范围或训练结果验收。

这些结果支持将预算隐式 PD + 模型重力前馈用于后续小规模仿真学习基线。原无前馈、普通 FF 和失败的显式 PD 对照保留。仍须明确：预算公式和 API 写入路径已审查，数值稳定性已实测；**尚无独立测量后端实际“驱动 + 外加 FF”总力矩的仪器证据**。`ImplicitActuator.applied_effort` 是估计字段，不能包装成该证明。日志中的预算、FF 和裁剪标志也不是实际总力矩测量。此模型仍非实机驱动辨识结果。

复现命令：`isaaclab.bat -p scripts/check_so101_physics_baseline.py --gravity on --drive budgeted_gravity_ff --physics-hz 120 --visualizer none`。

## 高频 API 成本复核（本轮不修改已测代码）

本机 PhysX articulation 实现第 1871–1874 行先重排预算缓冲，再调用 `set_dof_max_forces(wp.clone(..., device="cpu"), indices=cpu_env_ids)`。当前接口每个物理步调用一次，因此存在 GPU→CPU 复制及同步成本；另有重复创建限值 tensor 的小额开销。尚未做性能剖析，不能给出实际耗时或认定它已经是训练瓶颈。

后续可先剖析，再缓存静态限值 tensor。若要避免每步写预算，可以采用固定保守预算 b_fixed=L−G，其中 G 必须覆盖允许姿态、所有模型载荷/随机化下的 |g(q)| 上界，并满足 G≤L。这样每步 |f|≤G 即可继续得到同样的总力矩界；预算只在配置或载荷包络改变时重写。仅取本次保持或有限轨迹最大 FF 不能证明全动作域上界。运行时发现 |f|>G 必须拒绝该配置、限制 FF 或恢复动态预算，不能默默突破预算。固定预算还会减少部分姿态的可用驱动余量，须重做跟踪、稳定性及带球测试。本轮保留已测的逐步动态预算实现。
