param([ValidateSet('ideal','obs_only','command_only','delay','deadband','friction_low','friction_high','combined')][string]$Profile='combined')
$ErrorActionPreference='Stop'
Set-Location $PSScriptRoot
$env:PYTHONIOENCODING='utf-8'
$frames=Join-Path 'logs/validation/robustness_20261216' "$Profile/frames.jsonl"
& C:\PlayBall\IsaacLab3\isaaclab.bat -p scripts/replay_so101_recorded_usd.py --frames $frames --label $Profile --samples-only --visualizer kit --view top
