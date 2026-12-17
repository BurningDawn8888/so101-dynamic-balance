# Level 2 安装报告

安装日期：2026-12-12（America/New_York）

## 结论

Level 2 的 Windows 原生软件环境已安装完成，静态导入与 CUDA 验证通过。尚未启动 Isaac Sim 图形验证、训练 smoke test 或完整训练。

## 安装位置

- Isaac Lab：`C:\PlayBall\IsaacLab3`
- Python 环境：`C:\PlayBall\IsaacLab3\env_isaaclab`
- 安装日志：`C:\Users\ted88\.isaaclab\logs\install-20261212-level2.log`
- 安装配置：`C:\Users\ted88\.isaaclab\install_profile.yaml`

## 固定版本

- Isaac Lab：`v3.0.0`
- Git commit：`e3f7d9ff1f5d7f8280de3ece9000b7117f66bcf4`
- Python：3.12.13
- Isaac Sim：6.2.0.0
- PyTorch：2.11.0+cu130
- torchvision：0.26.0+cu130
- CUDA runtime：13.0
- RSL-RL：5.5.1
- Warp：1.17.0

## 硬件验证

- GPU：NVIDIA GeForce RTX 5090
- 显存：32 GB
- 驱动：610.88
- `torch.cuda.is_available()`：`True`
- PyTorch 识别 GPU：通过

## 静态验证

以下导入均成功：

- `isaacsim`
- `isaaclab`
- `rsl_rl`
- `numba`
- `warp`
- 项目的 `rebot_lab`
- 项目的 `rebot_lab.spec`

Isaac Lab 与 reBot 项目的 tracked Git 文件均保持干净。

## 依赖元数据提示

`pip check` 报告 Isaac Sim 对以下包声明了更严格的固定版本：

- `llvmlite`
- `click`
- `numpy`
- `psutil`

Isaac Lab 3.0 的官方故障排查文档说明：Isaac Sim 与 Isaac Lab 之间的这类版本元数据警告通常是良性的，只要文档规定的安装命令成功完成且运行时模块没有缺失。本次安装退出码为 0，核心导入、RSL-RL、CUDA 和 reBot 项目导入全部通过，因此没有为了消除 `pip check` 提示而强制降级这些包；强制降级反而会破坏 Isaac Lab 3.0 的测试版本组合。

## 磁盘占用

- Python 环境：约 18.17 GB
- IsaacLab3 目录合计：约 18.24 GB
- 本轮宿主磁盘已用空间增加约 21.9 GB，差额主要来自下载/包缓存。

## 使用方式

激活环境：

```powershell
Set-Location C:\PlayBall\IsaacLab3
.\env_isaaclab\Scripts\Activate.ps1
```

运行 Isaac Lab 命令时保持该环境激活，或者直接使用：

```powershell
C:\PlayBall\IsaacLab3\isaaclab.bat -p <script.py>
```

用户已明确接受 NVIDIA Omniverse EULA。运行 Isaac Sim 时可在当前会话设置：

```powershell
$env:OMNI_KIT_ACCEPT_EULA = "YES"
```

## 尚未执行

- Isaac Sim 空场景图形验证
- reBot FK 检查
- 64 环境、2 次迭代的训练 smoke test
- 2000 次迭代的完整训练

下一检查点应先运行最小 Isaac Sim / Isaac Lab smoke test；通过后再进入 reBot 小规模训练验证。
