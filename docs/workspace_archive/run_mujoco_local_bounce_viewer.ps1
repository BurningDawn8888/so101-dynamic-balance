$ErrorActionPreference = "Stop"
$repo = "C:\PlayBall\rebot-b601-pingpong"
$env:PYTHONPATH = "$repo\source;$repo\external\ReBot_Arm_DigitalTwin_RS"
Set-Location $repo
& "$repo\.conda-level1\python.exe" real\deploy_bounce.py `
    --backend mujoco `
    --policy deploy\policies\bounce_v10_local_it1999.npz `
    --yes `
    --viewer
