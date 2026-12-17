param(
    [ValidateSet('ideal','nominal','response_low','response_high','combined')][string]$Profile='nominal',
    [ValidateSet('top','side','perspective')][string]$View='top'
)
$ErrorActionPreference='Stop'
Set-Location $PSScriptRoot
$env:PYTHONIOENCODING='utf-8'
$frames=Join-Path 'logs/validation/real_response_new_20261216' "$Profile/frames.jsonl"
if (-not (Test-Path -LiteralPath $frames)) { throw "Evaluation not yet complete: $frames" }
& C:\PlayBall\IsaacLab3\isaaclab.bat -p scripts/replay_so101_recorded_usd.py --frames $frames --label "Real-response v2 model_599 $Profile" --samples-only --visualizer kit --view $View
