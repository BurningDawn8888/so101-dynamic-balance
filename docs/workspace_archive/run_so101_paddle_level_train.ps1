$ErrorActionPreference = "Stop"
$env:PYTHONUTF8 = "1"
$env:OMNI_KIT_ACCEPT_EULA = "YES"
$project = "C:\PlayBall\rebot-b601-pingpong"
$checkpoint = "$project\logs\rsl_rl\so101_paddle_reach\2026-12-13_13-03-40\model_1498.pt"

Set-Location -LiteralPath $project
& "C:\PlayBall\IsaacLab3\isaaclab.bat" -p "$project\scripts\train.py" `
    --visualizer none `
    --task Rebot-SO101-Paddle-Level-v0 `
    --num_envs 1024 `
    --max_iterations 500 `
    --checkpoint $checkpoint
exit $LASTEXITCODE
