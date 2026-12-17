# SO-101 最小 Reach 训练环境方案

## 1. 目标与边界

在已经通过验证的 SO-101 Isaac Lab articulation 上，建立一个最小的强化学习任务：策略控制 5 个手臂关节，使 `gripper_frame_link` 到达随机三维目标点。

本阶段：

- 只训练“末端位置到点”，不要求任意末端姿态；
- 夹爪保持固定，不进入 action；
- 只在 Isaac Lab 仿真中运行，不打开 COM24；
- 不做颠球、不接相机、不部署实机；
- 不复用 B601 checkpoint，只复用环境框架和 PPO 配置风格。

## 2. 关键设计决定

### 2.1 五维动作，而不是六维

动作顺序固定为：

1. `shoulder_pan`
2. `shoulder_lift`
3. `elbow_flex`
4. `wrist_flex`
5. `wrist_roll`

`gripper` 由独立 actuator 保持零位。这样不会把 LeRobot 的夹爪通道误当成第六个手臂自由度。

动作采用 `[-1, 1] → 安全关节限位 → EMA → position target`。第一版使用保守安全范围，不直接使用机械限位边缘；具体范围先由 URDF 限位和碰撞可视检查生成，再固化到 `so101_spec.py`。

### 2.2 只奖励位置

SO-101 手臂只有 5 DOF，无法在整个三维工作空间同时实现任意 6D 末端姿态。因此最小任务只计算末端位置误差，不加入 orientation reward。

环境内部可以继续使用 Isaac Lab 的 pose command 生成目标，但 observation 只提取其中的三维位置，不把无用四元数提供给策略。后续若任务需要球拍朝向，再单独定义受约束的位姿任务。

### 2.3 目标空间先测量再设定

不直接照搬 B601 的目标盒。先新增 workspace 采样脚本：

1. 在 SO-101 安全关节范围内采样；
2. 用独立 URDF FK 计算 `gripper_frame_link` 位置；
3. 排除过低、过近底座及明显自碰区域；
4. 选择一个内部保守长方体作为第一版训练目标区；
5. 用随机 IK/可达率检查保证目标盒大部分点可达。

初始目标区应位于机器人前方、桌面以上，最终数值以采样报告为准，不在方案阶段猜测。

## 3. 环境定义

### 场景

- 固定基座 SO-101；
- 地面/桌面平面；
- dome light；
- debug marker 显示目标点；
- 初始训练关闭 self-collision，与已验证的导入配置一致。

### 控制频率

- 物理频率：120 Hz；
- policy decimation：4；
- 策略频率：30 Hz；
- episode：6 秒；
- target 每 2 秒重采样。

30 Hz 与当前 LeRobot 常用控制/采集频率相符，也能降低最小实验成本。后续实机控制频率确定后再统一调整。

### Observation

按固定顺序拼接：

- 5 个 arm joint position；
- 5 个 arm joint velocity；
- 目标位置 3；
- 上一次 action 5。

总维度：18。所有 joint observation 必须使用 `SceneEntityCfg` 明确选取五个手臂关节，不能让 gripper 混入。

### Action

- 维度：5；
- joint-position target；
- 按关节名保持顺序；
- rescale 到安全范围；
- EMA 初值建议 `alpha=0.3`；
- 第一版不加入随机延迟。

### Reward

最小集合：

- 末端位置 L2 误差；
- 小尺度 `tanh` 精细到点奖励；
- action rate 小惩罚；
- arm joint velocity 小惩罚。

第一版不使用 orientation reward、复杂 curriculum、动力学随机化或 sim-to-real 噪声，先证明任务本身能学习。

### Reset 与 termination

- 每回合从安全零位附近小范围随机化五个 arm joints；
- gripper 固定零位；
- 超时结束；
- 初版没有碰撞终止，若观察到穿桌再增加末端高度/碰撞终止。

## 4. PPO 最小配置

- 网络：MLP `[128, 128]`，ELU；
- actor/critic 不共享额外视觉编码器；
- rollout steps：24；
- 初始环境数：1024；
- smoke test：32–64 env，20 iterations；
- 正式最小训练：2048 env，约 500–1000 iterations；
- checkpoint 间隔：50 iterations；
- 实验名：`so101_reach_minimal`。

先看学习曲线再决定是否扩大到 4096 env。Reach 很轻，不需要一开始追求最大 GPU 占用。

## 5. 实施文件

建议新增：

```text
source/rebot_lab/tasks/so101_reach/
  __init__.py
  so101_reach_env_cfg.py
  agents/
    __init__.py
    rsl_rl_ppo_cfg.py
tools/so101_workspace.py
scripts/eval_so101_reach.py
SO101_REACH_REPORT.md
```

同时只向 `source/rebot_lab/tasks/__init__.py` 增加任务注册导入；不修改 B601 reach 环境。

任务 ID 建议：

- `ReBot-SO101-Reach-v0`
- `ReBot-SO101-Reach-Play-v0`

## 6. 分阶段验证

### Gate A：配置与空间

- workspace 采样完成；
- 目标盒数值有报告依据；
- observation shape = 18；
- action shape = 5；
- gripper 不在 action/arm observation 中。

### Gate B：环境 smoke test

- 64 env reset/step 1000 次；
- 无 NaN、PhysX error 或越限；
- 目标 marker 与 reward 距离一致；
- gripper 保持零位；
- 随机 action 能移动末端且五个方向映射正确。

### Gate C：短训练

- 20 iterations 正常保存 checkpoint；
- reward/episode length 记录正常；
- loss 无 NaN；
- 可视化策略至少表现出向目标移动的趋势。

### Gate D：最小正式训练

在固定验证目标集上统计：

- 中位末端误差 ≤ 3 cm；
- 75% 目标最终误差 ≤ 5 cm；
- 没有关节超过安全范围；
- 连续可视化 2 分钟无发散。

达到这些指标即证明 SO-101 的最小 reach 训练链路成立。更高精度、方向控制和 sim-to-real 属于下一阶段。

## 7. 风险与限制

- 官方 URDF 动力学参数来自 CAD/估计值，当前训练结果只代表仿真可学习性；
- 临时 PD gains 尚未通过真实 STS3215 系统辨识；
- self-collision 关闭可能允许仿真中出现实机不安全姿态，因此目标空间和安全关节范围必须保守；
- 夹爪的 URDF 弧度与 LeRobot 0–100 映射尚未校准，本任务保持夹爪不动；
- 最小 reach checkpoint 不能直接部署到实机。
