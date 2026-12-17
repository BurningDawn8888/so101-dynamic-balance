$ErrorActionPreference = "Stop"
$env:OMNI_KIT_ACCEPT_EULA = "YES"
$project = "C:\PlayBall\rebot-b601-pingpong"
$launcher = "C:\PlayBall\IsaacLab3\isaaclab.bat"

Set-Location -LiteralPath $project
& $launcher -p "$project\scripts\so101_asset_viewer.py" --visualizer kit
exit $LASTEXITCODE

