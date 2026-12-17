# 阶段 1：Level 1 环境报告

检查日期：2026-12-10（America/New_York）

## 结论

阶段 1 环境验收通过。Ubuntu WSL2、独立 Python 3.11 环境、MuJoCo/OpenCV 等核心依赖以及 B601 MuJoCo 模型编译均已验证。尚未运行任何 Demo，未接触真实机械臂。

## WSL 环境

- 发行版：Ubuntu 24.04.5 LTS
- WSL：版本 2
- 内核：`6.18.33.2-microsoft-standard-WSL2`
- 默认用户：`ted88`
- 项目挂载：`/mnt/c/PlayBall/rebot-b601-pingpong`

## Python 环境

- 环境路径：`/home/ted88/venvs/rebot-level1`
- 环境管理工具：uv 0.13.14
- Python：CPython 3.11.18（uv 管理）
- NumPy：2.4.6
- PyYAML：6.0.4
- MuJoCo：3.3.7
- OpenCV：5.1.0.95（模块版本显示 5.1.0）
- 依赖检查：`uv pip check` 通过

该环境独立于 Windows Conda 和 `C:\lerobot`。

## 系统依赖

已安装 Level 1 所需的基础工具和图形运行库，包括：

- `curl`
- `ca-certificates`
- `build-essential`
- `pkg-config`
- `libgl1`
- `libegl1`
- `libglib2.0`
- `libx11`
- `libxrandr`
- `libxcursor`
- `libxinerama`
- `libxi`

APT 本次升级 15 个包、新装 56 个包，APT 估算新增约 242 MB。

## 项目与模型验证

以下导入通过：

- `rebot_lab`
- `rebot_lab.spec`
- `tools.mujoco_bounce_scene`
- `numpy`
- `yaml`
- `mujoco`
- `cv2`

B601 MuJoCo 模型仅执行编译构建，未启动仿真：

```text
nq=13
nv=12
nu=6
nbody=13
```

这说明模型资产、XML 生成和六个执行器能够被 MuJoCo 正确加载。

## 磁盘变化

- Level 1 venv：396,141,156 B，约 378 MiB
- uv 管理的 Python：85,610,251 B，约 81.6 MiB
- uv cache：395,749,971 B，约 377.4 MiB
- uv 可执行文件目录：40,249,204 B，约 38.4 MiB
- WSL 根文件系统已用空间增量：约 1.086 GiB
- 宿主 C 盘已用空间增量：约 1.155 GiB（包含 WSL VHD 扩容）

## 源码与安全边界

- 主仓库 tracked 文件保持干净。
- 未运行 `--backend real`。
- 未访问真实机械臂、CAN 或串口。
- 未启动板球平衡、颠球或回击 Demo。
- 未修改 `C:\lerobot`。

## 已知提示

从 WSL 对 `/mnt/c` 仓库执行 Git 命令时可能出现 `dubious ownership`。本阶段没有修改全局 Git 安全目录配置；Python 导入和模型编译不受影响。若后续确实需要从 WSL 执行 Git，再单独评估最小范围配置。

## 下一检查点

下一阶段是 Level 1 三个 MuJoCo Demo 验证，顺序为：

1. 板球平衡（普通放球与 20 cm 落球）
2. 连续颠球（作者提供的 `bounce_v10` 策略）
3. 高吊球回击（作者提供的 `return_lob_v4` 策略）

先使用 headless 模式，三个测试通过后才评估 viewer。进入该阶段前需用户确认。
