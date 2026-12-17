# SO-101 URDF → Isaac Lab 导入报告

日期：2026-12-12

## 结果

SO-101 follower 官方 URDF 已成功导入本机 Isaac Lab 3.0 / Isaac Sim 6.2，并完成关节扫描和独立 FK 交叉验证。测试过程未打开 COM24，未向实机发送命令。

## 资产

- 上游：`TheRobotStudio/SO-ARM100`
- 本地：`external/SO-ARM100/Simulation/SO101/`
- 提交：`141aea7bcac2744d92998e30268c413202a56f96`
- URDF：`so101_new_calib.urdf`
- 许可证：Apache-2.0
- 8 links、7 joints（6 movable）、34 mesh references
- 所有 mesh 路径存在
- URDF 建模总质量：0.632006 kg

## Isaac Lab 导入结果

Isaac articulation 识别顺序：

1. `shoulder_pan`
2. `shoulder_lift`
3. `elbow_flex`
4. `wrist_flex`
5. `wrist_roll`
6. `gripper`

该顺序与本机 LeRobot `so101_follower` 通道顺序一致。配置仍坚持按关节名映射，避免依赖 URDF XML 的逆序声明。

5 秒可视化关节扫描完成，进程正常退出（exit code 0）。六个关节均接受目标并保持在导入限位内。

## FK 验证

- 独立计算：项目的纯 NumPy `UrdfChain`
- 仿真读取：Isaac Lab PhysX articulation body pose
- tip link：`gripper_frame_link`
- 姿态：零位 + 10 组固定随机安全姿态
- 最坏位置误差：**0.0004 mm**
- 最坏方向误差：**0.0273°**
- 验收门槛：2 mm / 1°
- 结果：**PASS**

## 已知限制

1. 官方 URDF 将 `gripper` 描述为旋转关节 `[-0.174533, 1.745330] rad`；LeRobot 则使用 0–100 的线性抽象。官方 README 明确说明二者尚未完成映射，后续实机控制必须显式校准转换。
2. `gripper_frame_link` 是极小质量、零惯量的固定工具坐标 frame。当前 Isaac 导入和 FK 均通过，但静态审计保留警告。
3. 当前 PD/effort/velocity 参数只用于稳定查看资产，不是经过系统辨识的 STS3215 动力学模型，不能直接用于 sim-to-real。
4. self-collision 当前关闭；底座和高密度 STL collision 仍需在任务碰撞阶段进一步简化和检查。
5. Isaac 的“URDF 内没有 stiffness/damping”警告符合预期：导入 drive gains 被主动置零，实际测试 gains 由 `ImplicitActuatorCfg` 明确提供。

## 文件

- `source/rebot_lab/so101_spec.py`
- `source/rebot_lab/so101_assets.py`
- `tools/check_so101_urdf.py`
- `scripts/check_so101_fk.py`
- `scripts/so101_asset_viewer.py`
- `C:\PlayBall\run_so101_isaac_viewer.ps1`

## 手工查看

```powershell
powershell -ExecutionPolicy Bypass -File C:\PlayBall\run_so101_isaac_viewer.ps1
```

关闭 Isaac Lab 窗口即可结束。
