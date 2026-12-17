# 阶段 0：基线与环境边界报告

检查日期：2026-12-10（America/New_York）

## 结论

阶段 0 验收通过。项目源码无已跟踪修改，外部依赖固定在作者测试过的提交，现有 Level 1 前置环境通过基础完整性检查。自本阶段获批后，没有安装、下载或运行任何 Demo。

## 主仓库

- 路径：`C:\PlayBall\rebot-b601-pingpong`
- HEAD：`cbc27437bef9d10cd07ec8fc353f64e994f310dc`
- 分支：`main`
- 上游：`origin/main`
- tracked 工作区：干净
- staged diff：无
- unstaged tracked diff：无
- 唯一顶层未跟踪项：`.conda-level1/`
- `external/`：由项目 `.gitignore` 忽略

## Level 1 前置环境

- 路径：`C:\PlayBall\rebot-b601-pingpong\.conda-level1`
- 状态：方案暂停前已创建；本阶段只读检查
- 文件数：14,456
- 大小：436,557,769 B，约 416.3 MiB
- Python：3.11.18
- NumPy：2.4.6
- PyYAML：6.0.4
- OpenCV：5.1.0
- MuJoCo：3.3.7
- `pip check`：`No broken requirements found`
- 核心 import：全部通过

说明：MuJoCo 安装由方案暂停前已经启动的进程在后台完成，并非阶段 0 获批后新发起的安装。

## 外部仓库

### reBotArm_control_py

- 路径：`external/reBotArm_control_py`
- HEAD：`131dcf2c252802be54903e3f14c3222e16ce4125`
- 上游：`https://github.com/Seeed-Projects/reBotArm_control_py.git`
- 工作区：干净
- 判断：与项目文档测试提交 `131dcf2` 一致

### ReBot_Arm_DigitalTwin_RS

- 路径：`external/ReBot_Arm_DigitalTwin_RS`
- HEAD：`f1b95a6d748a403bd4a5f447d4a925f1789b083e`
- 上游：`https://github.com/Yang-Ci/ReBot_Arm_DigitalTwin_RS.git`
- 工作区：干净
- 判断：与项目文档测试提交 `f1b95a6` 一致

### 合计

- 文件数：729
- 大小：532,403,928 B，约 507.7 MiB

## 环境边界

- 未修改 `C:\lerobot`。
- 未连接或读取真实机械臂。
- 未访问 CAN、COM22、COM24 或其他真机端口。
- 未运行 `--backend real`。
- 未安装 Ubuntu WSL2。
- 未安装 Isaac Sim / Isaac Lab。
- 未运行 MuJoCo Demo 或强化学习训练。

## 下一检查点

按照已批准方案，下一步是阶段 1：安装 Ubuntu WSL2，并建立正式的 Level 1 Linux/Python 3.11 环境。该操作涉及系统发行版安装，需用户单独确认后执行。
