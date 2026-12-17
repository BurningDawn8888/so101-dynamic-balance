$ErrorActionPreference = "Stop"
$env:OMNI_KIT_ACCEPT_EULA = "YES"
$env:VIRTUAL_ENV = "C:\PlayBall\IsaacLab3\env_isaaclab"
$env:PATH = "C:\PlayBall\IsaacLab3\env_isaaclab\Scripts;" + $env:PATH
Set-Location "C:\PlayBall\rebot-b601-pingpong"
& "C:\PlayBall\IsaacLab3\isaaclab.bat" -p scripts\watch_bounce.py `
    --visualizer kit `
    --onnx deploy\policies\bounce_v10_local_it1999.onnx `
    --num_envs 16 `
    --speed 1
