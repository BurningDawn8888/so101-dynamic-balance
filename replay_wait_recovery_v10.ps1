param(
    [ValidateSet('sampled_gate','baseline','hold','force_update')][string]$Policy='sampled_gate',
    [ValidateSet('nominal','stress')][string]$Condition='nominal',
    [ValidateSet('top','side','perspective')][string]$View='top'
)
$ErrorActionPreference='Stop'
Set-Location $PSScriptRoot
$frames=Join-Path $PSScriptRoot "output/wait_recovery_v10_eval/$Policy/$Condition/frames.jsonl"
if (-not (Test-Path -LiteralPath $frames)) { throw "Evaluation frames not available: $frames" }
$env:PYTHONIOENCODING='utf-8'
& C:\PlayBall\IsaacLab3\isaaclab.bat -p scripts/replay_so101_recorded_usd.py --frames $frames --label "V10 recovery and learned wait: $Policy / $Condition" --samples-only --visualizer kit --view $View
