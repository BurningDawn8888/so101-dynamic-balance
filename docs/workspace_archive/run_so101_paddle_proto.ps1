$ErrorActionPreference = "Stop"
$env:OMNI_KIT_ACCEPT_EULA = "YES"
$env:PYTHONUTF8 = "1"
$project = "C:\PlayBall\rebot-b601-pingpong"

Set-Location -LiteralPath $project
& "C:\PlayBall\IsaacLab3\isaaclab.bat" -p "$project\scripts\so101_asset_viewer.py" `
    --visualizer kit --paddle_proto --amplitude 0
exit $LASTEXITCODE
