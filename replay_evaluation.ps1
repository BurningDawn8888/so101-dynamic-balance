$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
$env:PYTHONIOENCODING = 'utf-8'
& C:\PlayBall\IsaacLab3\isaaclab.bat -p scripts/replay_so101_recorded_usd.py --frames logs/validation/dynamic_policy_20261216_111243/frames.jsonl --visualizer kit --view perspective
