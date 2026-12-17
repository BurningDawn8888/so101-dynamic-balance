$ErrorActionPreference = "Stop"
$env:OMNI_KIT_ACCEPT_EULA = "YES"
$env:PYTHONUTF8 = "1"
$project = "C:\PlayBall\rebot-b601-pingpong"
$checkpoint = "$project\logs\rsl_rl\so101_reach_minimal\2026-12-13_10-27-02\model_499.pt"

Set-Location -LiteralPath $project
& "C:\PlayBall\IsaacLab3\isaaclab.bat" -p "$project\scripts\play.py" `
    --task Rebot-SO101-Reach-Play-v0 --checkpoint $checkpoint --visualizer kit
exit $LASTEXITCODE

