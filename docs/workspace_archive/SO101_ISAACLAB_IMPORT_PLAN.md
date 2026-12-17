# SO-101 URDF 导入 Isaac Lab 方案

## 1. 本阶段目标

把本机标准 **SO-101 follower** 的官方 URDF 及网格导入现有 Windows 原生 Isaac Lab 3.0 / Isaac Sim 6.2 环境，并完成运动学、动力学和可视化检查。

本阶段只验证机器人资产，不连接 COM24 实机、不运行颠球训练、不改写已有 B601 策略。

## 2. 已确认的本机基线

- LeRobot 源码：`C:\lerobot`
- Isaac Lab：`C:\PlayBall\IsaacLab3`
- 现有实验工程：`C:\PlayBall\rebot-b601-pingpong`
- 本机机器人类型：`so101_follower`
- follower 串口：COM24（本阶段不会打开）
- LeRobot 关节顺序：
  1. `shoulder_pan`
  2. `shoulder_lift`
  3. `elbow_flex`
  4. `wrist_flex`
  5. `wrist_roll`
  6. `gripper`
- SO-101 是 **5 个手臂自由度 + 1 个夹爪通道**，不是 B601 的 6 轴手臂。因此后续任务不能直接复用 B601 的观测、动作维度或策略权重。

## 3. 资产来源与版本选择

首选 LeRobot 官方资产集合中的：

- `so101/so101_new_calib.urdf`
- URDF 引用的全部 meshes

理由：本机 LeRobot 的 Isaac Teleop 示例本身使用这套资产；`new_calib` 采用各关节量程中点作为虚拟零位，与当前 LeRobot 的新校准约定相匹配。

实施时把资产固定复制到工程内，例如：

```text
assets/so101/
  urdf/so101_new_calib.urdf
  meshes/...
  SOURCE.md
```

`SOURCE.md` 记录来源 URL、下载日期、版本/提交标识及许可证，保证训练可复现。第一版不以预转换 USD 替代 URDF；USD 只作为导入结果或交叉检查对象。

## 4. 实施步骤

### 4.1 获取并冻结官方资产

1. 优先检查 LeRobot 缓存 `HF_LEROBOT_HOME/robot-urdfs/so101/`。
2. 若缓存不完整，使用 LeRobot 已有的官方同步逻辑下载 URDF 和 meshes。
3. 验证 URDF 中每个 mesh 路径都存在。
4. 将完整资产复制进实验工程，记录哈希和来源。

### 4.2 静态审计 URDF

编写只读检查脚本并生成报告，核对：

- 关节名称和顺序与 LeRobot 完全一致；
- root link、末端 link、夹爪 link 名称；
- revolute/prismatic/mimic 关节类型；
- 关节轴、上下限、速度和 effort；
- link 质量、惯量张量是否合法；
- visual/collision mesh 单位及坐标变换；
- 是否有缺失 collision、过密三角网格或 base 碰撞异常。

不对缺失的质量、惯量、力矩参数进行猜测。若官方文件缺失关键动力学数据，先标记为“仅运动学可用”，再单独建立待测参数表。

### 4.3 建立 Isaac Lab ArticulationCfg

新增独立 SO-101 配置，不修改 B601 配置：

- 使用 `sim_utils.UrdfFileCfg` 导入；
- Windows / Isaac Lab 3.0 下采用已验证的 `fix_root_link=True` 路径；
- 首轮关闭 self-collision，避免网格接触掩盖导入问题；
- 保留固定关节，便于明确末端 frame；
- 导入器的默认 drive gains 设为 0，再由 `ImplicitActuatorCfg` 明确设置；
- actuator 按 5 个手臂关节和 1 个 gripper 分组；
- 初始姿态选用 URDF 新校准零位附近的安全折叠姿态。

第一轮使用保守的仿真 PD 参数，只为稳定地查看和扫关节。真实 STS3215 的速度、力矩、摩擦和控制器参数必须在后续系统辨识阶段校准，不能把 B601 的参数复制过来。

### 4.4 最小可视化场景

新增一个独立启动脚本，内容仅包括：

- 地面、灯光和一台 SO-101；
- GUI 中显示 articulation；
- 逐关节低速正弦扫动；
- 可选显示 joint frame / collision shape；
- 不访问实机串口。

先以 1 个环境观察网格、坐标轴和关节方向，再以 16 个环境做稳定性 smoke test。

### 4.5 运动学交叉验证

至少选取 10 组关节姿态（零位、各轴正负中间值、折叠位和随机安全位），比较：

1. URDF 独立 FK 计算的末端位姿；
2. Isaac Lab 读取的末端 link 位姿。

建议验收误差：

- 末端位置误差不超过 2 mm；
- 末端方向误差不超过 1°；
- 所有关节的正方向与 LeRobot 命令方向一致。

这里尤其要检查 `wrist_roll` 与 `gripper`，避免“画面能动但符号或零位错误”。

### 4.6 动力学与碰撞 smoke test

- 固定底座，在重力下保持 30 秒，无 NaN、爆炸或根节点漂移；
- 所有关节不能越过 URDF 限位；
- 单关节扫描时没有错误的 link 穿插；
- 打开 collision 可视化，检查桌面侧的关键碰撞体；
- 16 个并行环境运行 1 分钟，无 PhysX 错误。

## 5. 验收产物

完成后应交付：

```text
assets/so101/                         固定版本的 URDF 与 meshes
source/rebot_lab/so101_assets.py      Isaac Lab articulation 配置
scripts/so101_asset_viewer.py         可视化与逐关节扫动
scripts/check_so101_urdf.py            URDF 静态审计
scripts/check_so101_fk.py              FK 交叉验证
SO101_ISAACLAB_IMPORT_REPORT.md         结果、误差、截图和已知限制
```

具体文件名可以随现有工程风格小幅调整，但 SO-101 与 B601 的配置必须保持隔离。

## 6. 完成判据

只有同时满足以下条件，才算“成功导入”：

- 官方 URDF 与所有 meshes 可离线加载；
- Isaac Lab GUI 中外观、基座方向和装配关系正确；
- 6 个通道名称、顺序、零位和正方向与 LeRobot 一致；
- FK 误差通过 2 mm / 1° 门槛；
- 关节限制生效；
- 单环境和 16 环境稳定性测试通过；
- 没有打开 COM24，也没有向实机发送命令。

## 7. 后续阶段（不属于本次导入）

导入通过后再分两步推进：

1. 为 SO-101 建立 reach/跟踪类最小任务，确认 5-DOF 可达空间和控制性能；
2. 重新设计 SO-101 的球拍安装、动作空间、奖励和训练配置。

B601 的 `model_1999.pt` 不能直接用于 SO-101：两台机械臂的自由度含义、几何、动力学和动作维度不同，但 B601 项目的训练框架和验证流程可以复用。
