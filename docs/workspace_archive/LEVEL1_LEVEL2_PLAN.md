# reBot B601 乒乓球项目：Level 1 / Level 2 学习与复现方案

## 1. 目标与范围

本方案只复现仓库的前两个级别：

- **Level 1：MuJoCo 仿真运行**——使用作者提供的 B601-RS 模型、控制器和已训练策略，运行板球平衡、连续颠球和高吊球回击三个 Demo。
- **Level 2：Isaac Lab 强化学习训练**——在 Isaac Sim / Isaac Lab 中重新训练 B601-RS 的颠球策略，导出策略后回到 MuJoCo 验证。

明确不在本阶段范围内：

- 不连接、不读取、不驱动本机 SO-101 或任何真实机械臂。
- 不运行任何带 `--backend real` 的命令。
- 不配置真实 CAN 总线、RealSense 相机或真机标定。
- 不尝试把 B601-RS 策略直接部署到 SO-101。
- 不修改项目安全限制或真机控制参数。

## 2. 当前已知条件

| 项目 | 当前状态 | 判断 |
|---|---|---|
| 操作系统 | Windows 11，WSL 功能已启用，但尚无 Linux 发行版 | Level 1 需要补充 Linux 环境；Level 2 可走 Windows 原生 |
| GPU | NVIDIA RTX 5090，32 GB 显存 | 满足 Level 2 |
| 驱动 | NVIDIA 610.88 | 高于 Isaac Lab 3.0 的 Windows 最低要求 |
| 磁盘 | C 盘可用约 1.1 TB | 充足，Level 2 建议预留 100–150 GB |
| 当前 LeRobot | `C:\lerobot`，主要使用 Python 3.12 | 不复用、不修改 |
| Windows Conda | 当前 PowerShell 中曾出现系统 DLL relocation 错误 | 不作为新环境基础 |
| 项目仓库 | `C:\PlayBall\rebot-b601-pingpong` | 已克隆 |
| Isaac Sim/Lab | 未发现已有安装 | 需要单独安装 |

当前仓库中已经出现一个未纳入 Git 的 `.conda-level1/` 目录，且 `external/` 已存在。它们来自方案确认前的前置尝试。正式实施前只做检查，不默认信任或删除；确认内容和完整性后，决定复用、隔离或经用户同意后清理。

## 3. 总体技术路线

采用两个相互隔离的环境：

```text
Level 1：WSL2 Ubuntu + Python 3.11 + MuJoCo
                         |
                         | 共享 .npz 策略文件
                         v
Level 2：Windows 原生 + Python 3.12 + Isaac Sim 6.2 + Isaac Lab 3.0
```

选择理由：

- 项目 Level 1 文档明确以 Linux、Python 3.10/3.11 为验证平台，WSL2 可以最大程度照抄作者命令。
- Isaac Sim 6.2 / Isaac Lab 3.0 官方支持 Windows 11；WSL2 不是首选的 Isaac Sim 工作站平台。
- 项目的 `il.sh` 只是 Linux 启动包装器，训练核心脚本可由 Windows 的 `isaaclab.bat -p` 调用。
- 两个环境完全分开，避免破坏现有 `C:\lerobot` 和 Windows Conda。

## 4. 目录与环境设计

建议目录：

```text
C:\PlayBall\
├── rebot-b601-pingpong\       # 项目源码、策略、训练日志
├── IsaacLab3\                 # Isaac Lab v3.0.0
│   └── env_isaaclab\          # Level 2 Python 3.12 环境
└── LEVEL1_LEVEL2_PLAN.md       # 本方案
```

Level 1 环境建议放在 WSL 的 Linux 文件系统中，以避免把大量 Python 小文件放在 `/mnt/c` 上导致性能下降：

```text
~/venvs/rebot-level1/           # Level 1 Python 3.11 虚拟环境
```

项目源码仍可从 `/mnt/c/PlayBall/rebot-b601-pingpong` 访问。若实测 I/O 明显偏慢，再在 WSL 内建立独立源码副本；不能让两个副本同时产生未经同步的修改。

## 5. 分阶段实施计划

### 阶段 0：基线与变更边界

操作：

1. 记录项目 Git 状态、提交号和两个外部仓库的提交号。
2. 检查 `.conda-level1/` 与 `external/` 的来源、大小和完整性。
3. 确认没有 tracked 源码被前置尝试修改。
4. 建立运行结果记录，包括命令、版本、退出码和关键指标。

验收标准：

- 项目 tracked 文件保持干净。
- 所有后续环境、缓存和日志都有明确位置。
- 未触碰 `C:\lerobot`、真实机械臂或真机端口。

检查点：向用户报告基线结果，得到继续许可后进入阶段 1。

### 阶段 1：Level 1 基础环境

计划动作：

1. 安装 Ubuntu WSL2 发行版。优先选择项目及 Python 依赖兼容性稳定的 Ubuntu 24.04；若实际包兼容性出现问题，再评估 Ubuntu 22.04，不静默更换。
2. 首次启动后更新基础包，并安装 Git、Python 3.11、venv 和必要的图形/视频运行库。
3. 创建独立的 `rebot-level1` Python 3.11 环境。
4. 安装最小依赖：`numpy`、`pyyaml`、`mujoco`、`opencv-python`。
5. 核对并固定两个外部依赖仓库版本：
   - `Seeed-Projects/reBotArm_control_py`：优先提交 `131dcf2`
   - `Yang-Ci/ReBot_Arm_DigitalTwin_RS`：优先提交 `f1b95a6`

验收标准：

- WSL 中 `python --version` 为 3.11.x。
- `import numpy, yaml, mujoco, cv2` 全部成功。
- 项目包和 B601-RS MuJoCo 模型能够导入。
- 不要求打开图形窗口；先完成 headless 验证。

检查点：报告安装版本、磁盘增量和导入测试结果，经确认后进入 Demo 验证。

### 阶段 2：Level 1 三个 MuJoCo Demo

按风险和复杂度依次运行：

#### 2.1 板球平衡

```bash
python real/balance_ball.py --backend mujoco --yes --episodes 3
python real/balance_ball.py --backend mujoco --yes --episodes 3 --sim-drop-height 0.2
```

验收标准：

- 进程正常退出，无 Python traceback。
- 每局输出是否稳定的结果。
- 普通放球和 20 cm 落球两种测试均完成。

#### 2.2 连续颠球

```bash
python real/deploy_bounce.py \
  --backend mujoco \
  --policy deploy/policies/bounce_v10_it7996.npz \
  --yes
```

验收标准：

- 策略文件加载成功。
- 多个球局能够运行并输出持续时间、击球次数和最高点。
- 结果量级与作者说明的约 20 cm 目标高度相符；记录实际统计，不只判断“能运行”。

#### 2.3 高吊球回击

仅为 MuJoCo 创建示例相机外参：

```bash
mkdir -p logs/calib
cp config/calib_example/cams_to_base.json logs/calib/
python real/deploy_return.py \
  --backend mujoco \
  --policy deploy/policies/return_lob_v4_explore_it4500.npz \
  --yes
```

验收标准：

- 策略加载并完成多个来球回合。
- `skipped (path outside the hit zone)` 被记录但不视为故障。
- 区分“策略回击”“安全区跳过”和真正运行错误。

可选图形验证：三个 headless 测试都通过后，再使用 `--viewer`。WSL 图形显示只作为学习体验，不作为核心验收条件。

阶段产物：

- 三个 Demo 的命令与日志。
- Level 1 版本清单。
- 成功率、颠球高度、回击/跳过结果摘要。
- 一份问题与源码阅读入口清单。

检查点：Level 1 验收报告经用户确认后，才进入 Level 2 安装。

### 阶段 3：Level 2 安装前准备

计划动作：

1. 检查 Windows Long Paths；若关闭，提出管理员级注册表修改请求，得到许可后再执行。
2. 让用户阅读并明确接受 NVIDIA Isaac Sim EULA。Agent 不代替用户静默接受。
3. 在 `C:\PlayBall\IsaacLab3` 克隆 Isaac Lab `v3.0.0`。
4. 使用独立 Python 3.12 虚拟环境，优先使用 `uv`，避开当前异常的 Conda。
5. 安装严格固定版本：
   - Isaac Sim `6.2.0.0`
   - Isaac Lab `v3.0.0`
   - PyTorch `2.11.0`
   - torchvision `0.26.0`
   - CUDA 13.0 wheel
   - Isaac Lab 的 `rl[rsl-rl]` 与 `visualizer[kit]` 依赖

预计占用：预留 100–150 GB，包括包、扩展缓存、shader 缓存、训练日志和检查点。

验收标准：

- `torch.cuda.is_available()` 为 `True`。
- 能识别 RTX 5090 和合理的显存容量。
- Isaac Sim 与 Isaac Lab 版本正确。
- 项目现有 LeRobot 环境未被修改。

检查点：报告下载量、实际磁盘增量、版本与 GPU 测试结果，经确认后运行 smoke test。

### 阶段 4：Level 2 最小 smoke test

依次执行：

1. Isaac Lab 空场景启动测试。
2. 项目的 B601-RS FK/模型检查。
3. 64 个并行环境、2 次迭代的颠球训练。

计划命令形式：

```powershell
C:\PlayBall\IsaacLab3\isaaclab.bat -p scripts\train.py `
  --task Rebot-B601-Bounce-v10 `
  --num_envs 64 `
  --max_iterations 2
```

具体启动路径和参数以安装后 `isaaclab.bat --help` 及项目脚本实际解析结果为准，不盲目执行未经验证的命令。

验收标准：

- Isaac Sim 能启动并退出。
- B601-RS 资产、关节和任务注册成功。
- 两次训练迭代完成，无 CUDA OOM、NaN 或资产加载错误。
- 产生预期日志与最小检查点。

检查点：展示 smoke test 的训练速度、显存占用和错误摘要，经确认后才开始完整训练。

### 阶段 5：Level 2 完整训练与导出

第一轮只训练项目最成熟的颠球任务：

```powershell
C:\PlayBall\IsaacLab3\isaaclab.bat -p scripts\train.py `
  --task Rebot-B601-Bounce-v10 `
  --max_iterations 2000
```

执行原则：

- 初始并行环境数量采用项目默认值；若 RTX 5090 显存或吞吐表现异常，再基于测量调整。
- 训练期间记录 iteration、reward、episode length、GPU 显存、吞吐和预计剩余时间。
- 不因短期奖励波动擅自修改奖励函数或超参数。
- 首次完整训练成功后，再考虑训练回击任务或修改颠球高度。

训练结束后：

1. 选取最终或表现最佳检查点。
2. 导出 `.onnx` 和 `.npz`。
3. 给自训练策略使用新名称，绝不覆盖作者原始策略。
4. 在 Level 1 的 MuJoCo 环境中运行导出策略。
5. 与作者策略比较击球次数、持续时间和最高点。

验收标准：

- 完成目标迭代并保存检查点。
- 导出文件能够由 `real/deploy_bounce.py` 加载。
- 新策略在 MuJoCo 中完成至少一次完整的标准测试。
- 形成作者策略与自训练策略的量化对比。

## 6. 学习路线

在每个阶段穿插阅读，不只追求“跑起来”：

1. `source/rebot_lab/spec.py`：关节、限位、增益、频率、观测布局。
2. `real/drivers.py`：MuJoCo 与真实后端如何被同一接口替换。
3. `real/balance_ball.py`、`source/rebot_lab/balance.py`：经典 PID/Kalman 控制。
4. `real/deploy_bounce.py`：策略部署主流程。
5. `source/rebot_lab/perception/ekf.py`：球的状态估计。
6. `source/rebot_lab/policy_io.py`：Isaac Lab 与部署端观测/动作的一致性。
7. `source/rebot_lab/tasks/bounce/` 与 `source/rebot_lab/mdp/`：强化学习环境、奖励、随机化和动作。
8. `scripts/train.py`：训练入口和配置覆盖方式。

每完成一个 Demo，输出一页简短笔记：输入、状态估计、控制/策略、动作、奖励或评价指标。

## 7. 子 agent 分工与监督机制

在用户批准实施后，按以下职责分工：

| 角色 | 职责 | 禁止事项 |
|---|---|---|
| 主 agent | 维护方案、审批阶段切换、汇总证据、处理冲突、向用户沟通 | 不跳过检查点，不静默扩大范围 |
| Level 1 agent | WSL/Python 环境、外部依赖、三个 MuJoCo Demo 和日志 | 不运行 `--backend real`，不改真机代码参数 |
| Level 2 agent | Windows Isaac Sim/Lab 环境、smoke test、训练和导出 | 未经确认不开始大型下载或完整训练 |
| 验证 agent | 独立检查版本、Git 状态、日志和验收指标 | 不修改其他 agent 的环境或源码 |

监督规则：

- 每个 agent 只拥有自己的环境和明确目录，避免同时修改同一文件。
- 每个阶段结束后先停止，提交结果和差异，再由主 agent 决定下一步。
- 安装系统组件、管理员修改、接受 EULA和长时间完整训练都需要单独确认。
- 任何 agent 一旦发现真实机械臂端口、CAN 或 `--backend real`，立即停止并报告。

## 8. 风险与应对

| 风险 | 影响 | 应对 |
|---|---|---|
| WSL 尚无发行版 | Level 1 无法按作者环境开始 | 先安装并验证 Ubuntu，再创建独立 Python 环境 |
| Windows Conda 异常 | 新环境可能不可重复 | Level 2 使用独立 `uv` venv；不依赖当前 Conda |
| Isaac Sim 首次安装很大 | 下载慢、磁盘占用高 | 安装前报告预计体积；预留 100–150 GB；分阶段验证 |
| 首次 shader 编译耗时 | 看似卡住 | 保留可见日志，允许较长首次启动时间，不重复启动多个实例 |
| RTX 5090 与固定软件组合出现兼容问题 | Level 2 启动或训练失败 | 保持官方版本组合；先最小场景，再 2-iteration smoke test |
| WSL 图形窗口问题 | 无法看到 MuJoCo viewer | 核心验收使用 headless；viewer 作为可选项 |
| 外部仓库最新版漂移 | 模型或 API 不匹配 | 固定作者测试过的提交号 |
| 示例相机外参被误认为真机标定 | 后续使用混淆 | 明确标记仅供 MuJoCo；本项目不进入 Level 3 |
| 多 agent 同时改动 | 环境和日志互相污染 | 目录所有权、阶段锁和独立验证 |

## 9. 回滚与清理原则

- 项目源码通过 Git 状态确认，不使用 `git reset --hard` 或其他破坏性命令。
- 所有新策略使用新文件名，保留作者原始策略。
- Python 环境、Isaac Lab 和缓存放在明确目录，必要时可按目录清理。
- 删除环境、缓存或前置尝试目录前，先列出精确路径、大小和影响，并取得用户确认。
- 不修改或删除 `C:\lerobot` 中的现有代码、模型、输出和标定。

## 10. 阶段交付物

最终应得到：

1. 可重复执行的 Level 1 环境记录。
2. 三个 MuJoCo Demo 的运行日志和结果摘要。
3. Level 1 源码学习笔记。
4. 可重复执行的 Level 2 环境记录。
5. Isaac Lab smoke test 结果。
6. 一次完整颠球训练的日志和检查点。
7. 导出的 `.npz` / `.onnx` 策略。
8. 作者策略与自训练策略的 MuJoCo 对比报告。

## 11. 审批顺序

实施时严格按以下顺序逐项确认：

1. 批准阶段 0：基线检查。
2. 批准安装 Ubuntu WSL2。
3. 批准 Level 1 Python 依赖安装。
4. 批准 Level 1 三个 Demo 验证。
5. 审阅 Level 1 报告。
6. 批准 Windows Long Paths 修改与 NVIDIA EULA。
7. 批准 Isaac Sim / Isaac Lab 大型下载和安装。
8. 批准 Level 2 smoke test。
9. 审阅 smoke test 报告。
10. 批准约 2000 次迭代的完整训练。

在本方案获得确认前，不继续任何安装、仿真或训练操作。
