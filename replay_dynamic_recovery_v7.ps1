param(
    [ValidateSet('candidate','baseline','hold')][string]$Policy='candidate',
    [ValidateSet('nominal','stress')][string]$Condition='nominal',
    [ValidateSet('top','side','perspective')][string]$View='top'
)
$ErrorActionPreference='Stop'
Set-Location $PSScriptRoot
$frames=Join-Path $PSScriptRoot "output/dynamic_recovery_v7_eval/$Policy/$Condition/frames.jsonl"
if (-not (Test-Path -LiteralPath $frames)) { throw "Evaluation frames not available: $frames" }
$env:PYTHONIOENCODING='utf-8'
& C:\PlayBall\IsaacLab3\isaaclab.bat -p scripts/replay_so101_recorded_usd.py --frames $frames --label "V7 dynamic recovery: $Policy / $Condition | disturbances at 8s and 18s | simulation recording" --samples-only --visualizer kit --view $View
