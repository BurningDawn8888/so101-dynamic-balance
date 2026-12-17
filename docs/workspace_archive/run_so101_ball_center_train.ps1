$ErrorActionPreference = "Stop"
$env:PYTHONUTF8 = "1"
$env:OMNI_KIT_ACCEPT_EULA = "YES"
$project = "C:\PlayBall\rebot-b601-pingpong"
$checkpoint = "$project\deploy\policies\so101_ball_center_warm_start.pt"

Set-Location -LiteralPath $project
& "C:\PlayBall\IsaacLab3\isaaclab.bat" -p "$project\scripts\train.py" `
    --visualizer none `
    --task Rebot-SO101-Ball-Center-v0 `
    --num_envs 1024 `
    --max_iterations 1000 `
    --checkpoint $checkpoint
exit $LASTEXITCODE
