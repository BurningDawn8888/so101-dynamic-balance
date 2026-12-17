# SO-101 水平球拍建模与训练方案

## 1. 问题确认

当前 `model_499.pt` 是 position-only reach 策略，只让 `gripper_frame_link` 到达目标 XYZ，没有任何姿态奖励。因此夹爪在截图中竖直或以任意姿态到点是预期行为，但不能直接用于球拍任务。

SO-101 有 5 个手臂自由度。圆形球拍任务可以定义为：

- 球拍中心 XYZ：3 个约束；
- 球拍法向保持竖直：2 个倾角约束；
- 绕拍面法向的 yaw：不约束。

总计 5 个有效约束，与 SO-101 的 5 DOF 匹配。它理论上可以到点并保持圆拍水平，但可达空间会比 position-only reach 更小，必须重新计算。

## 2. 球拍坐标系与直接夹持方案

新增固定 link `paddle`：

- parent：暂定 `gripper_frame_link`；
- 原点：球拍击球面中心；
- `+Z`：击球面法向；
- `+X/+Y`：拍面内方向，圆拍任务不关心绕 `+Z` 的旋转。

首选原型是让夹爪直接夹住硬纸板/轻质板材，并把夹爪锁在固定闭合位置。这里不要求额外支架；纸板相对夹爪的插入方向、深度和夹持角度本身就定义了固定安装变换。

官方 URDF 零位下，`gripper_frame_link` 的局部 `+X` 基本朝向世界下方，而局部 `+Z` 朝前。只有在纸板的实际夹持方式使拍面法向与夹爪 `-X` 对齐时，才采用以下初始旋转：

```text
gripper_frame_link → paddle: rpy = (0, -π/2, 0)
```

它使 `paddle +Z` 对齐 gripper frame 的 `-X`，零位附近拍面法向接近竖直向上。官方 CAD 校准仍留下约 2.8° 倾角，需要由关节姿态补偿。如果纸板采用其他插入方向，则以实际测得的相对旋转为准。

该旋转仅用于仿真运动学原型，不代表真实纸板夹持姿态已经测量完成。支架只是以后提高重复安装精度的可选方案，不是本项目的前置条件。

## 3. 第一阶段：纯运动学原型

### 3.1 生成独立 SO-101 paddle URDF

不修改官方原始 URDF，生成新的派生资产，例如：

```text
external/SO-ARM100/Simulation/SO101/so101_cardboard_paddle_proto.urdf
```

首版 `paddle` 使用与计划实物一致的正方形薄板：

- 长宽：170 × 170 mm；
- 挡球框：四周高 10 mm，原型壁厚暂用 3 mm；
- 原点：正方形击球面中心；
- 厚度：待测，运动学原型可暂用明确标记的 2 mm 占位值；
- 夹持方式：从一条边的中央夹持；官方 `gripper_frame_link` 已由固定 joint 从 `gripper_link` 向夹持端偏移约 98 mm，因此视为夹持端参考 frame，不再重复叠加 65 mm 夹爪长度；
- 原型夹入深度：65 mm，纸板顶到夹爪最里面；
- 原型拍心偏移：从 `gripper_frame_link` 沿纸板伸出方向 `85 - 65 = 20 mm`；
- 固定 joint；
- 使用明确标记的临时质量和惯量；
- gripper joint 固定在实际夹紧纸板时的闭合值；
- gripper 保持零位，不参与动作。

所有临时参数必须在文件和报告中标注 `PROTOTYPE / NOT FOR SIM2REAL`。

### 3.2 水平姿态工作区求解

不能沿用当前 reach 目标盒。新增求解脚本，对安全关节范围执行多初值数值优化：

```text
误差 = [paddle_center - target_xyz, weight * normal_x, weight * normal_y]
```

其中只约束法向朝上，不约束绕法向 yaw。

步骤：

1. 在 URDF 中间 70% 关节范围内采样初值；
2. 求水平 home pose；
3. 在候选 XYZ 网格上求解 position + horizontal-normal；
4. 排除低于桌面、接近限位和明显自碰姿态；
5. 选择一个保守、连续可达的目标盒；
6. 输出位置误差、倾角和关节裕量报告。

粗筛门槛：位置 ≤ 5 mm、倾角 ≤ 5°。训练目标盒只取其中倾角 ≤ 3° 且具有足够关节裕量的内部区域。

## 4. 第二阶段：水平球拍 Reach 环境

新增独立任务，不覆盖当前 SO-101 reach：

- `Rebot-SO101-Paddle-Reach-v0`
- `Rebot-SO101-Paddle-Reach-Play-v0`

### Action

- 5 个手臂关节；
- 夹爪固定；
- 关节位置 EMA；
- 使用重新求得的安全窗口。

### Observation

建议第一版 21 维：

- arm joint position：5；
- arm joint velocity：5；
- target XYZ：3；
- 当前 paddle normal XYZ：3；
- last action：5。

加入当前法向能让策略直接观察水平误差；不提供无关的完整四元数。

### Reward

- 球拍中心位置误差；
- 位置精细奖励；
- 水平倾角惩罚/奖励，只使用 `normal_z` 或 `normal_x, normal_y`；
- action rate；
- arm joint velocity；
- 可选：倾角超过 8–10° 的强惩罚。

不使用 `ee_orientation_error`，因为它会错误惩罚圆形球拍无关的 yaw。

### Reset

- 围绕求得的水平 home pose 小范围随机化；
- 夹爪固定零位；
- 第一版无延迟、无噪声、无 domain randomization；
- 先训练无球任务。

## 5. 验证门槛

### 运动学 Gate

- `paddle +Z` 定义和可视化正确；
- 水平 home pose 倾角 ≤ 2°；
- 目标盒内数值解覆盖率 ≥ 95%；
- 位置解误差 P95 ≤ 5 mm；
- 倾角 P95 ≤ 3°。

### 环境 Gate

- action shape = 5；
- observation shape = 21；
- gripper 不进入策略；
- 64 env smoke test 无 NaN；
- paddle normal 与画面姿态一致；
- 不发生明显穿桌/穿臂。

### 训练 Gate

先做短训练，再做约 500 轮正式训练。独立 1024 目标评估要求：

- position median < 5 mm；
- position P95 < 10 mm；
- tilt median < 2°；
- tilt P95 < 3°；
- tilt max < 5°；
- `<10 mm 且 <3°` 联合成功率 ≥ 90%；
- 夹爪保持固定。

## 6. 实物支架前必须测量的参数

以下参数不能从截图或现有 B601 设计推断：

- SO-101 实际夹持父点；
- `gripper_frame → cardboard center` 的 XYZ；
- 纸板插入方向、深度、夹持旋转和重复安装误差；
- 纸板形状为 170 × 170 mm 正方形，四周挡框高 10 mm；底板厚度、框壁厚度和总质量仍需测量；
- 实物夹爪总长约 65 mm，纸板按顶到最里面建模；官方 `gripper_frame_link` 在夹持端附近，因此相对该 frame 的拍心只外推 `75 - 65 = 10 mm`；这些值仍需实测；
- 纸板的 COM、惯量和弯曲刚度；
- 纸板与夹爪的简化碰撞外形；
- 夹爪闭合位置、夹紧力和防滑方式；
- 拍面摩擦和球拍恢复系数；
- 腕部回差、底座水平偏差。

实物纸板的夹持方式确定后必须更新派生 URDF、重新验证工作区并重新训练。如果纸板会滑动或明显弯曲，它就不能再被视为固定刚体；应先改善夹持，或在模型中加入相应不确定性。虚拟原型策略不能直接部署到实机。

## 7. 计划产物

```text
tools/make_so101_paddle_urdf.py
tools/so101_horizontal_workspace.py
assets/so101/urdf/so101_horizontal_paddle_proto.urdf
source/rebot_lab/tasks/so101_paddle_reach/
scripts/eval_so101_paddle_reach.py
SO101_HORIZONTAL_PADDLE_REPORT.md
```
