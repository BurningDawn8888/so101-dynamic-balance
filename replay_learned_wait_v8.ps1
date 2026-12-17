param(
    [ValidateSet('candidate','baseline','hold','force_update')][string]$Policy='candidate',
    [ValidateSet('nominal','stress')][string]$Condition='nominal',
    [ValidateSet('top','side','perspective')][string]$View='top'
)
$ErrorActionPreference='Stop'
Set-Location $PSScriptRoot
$frames=Join-Path $PSScriptRoot "output/learned_wait_v8_eval/$Policy/$Condition/frames.jsonl"
if (-not (Test-Path -LiteralPath $frames)) { throw "Evaluation frames not available: $frames" }
$env:PYTHONIOENCODING='utf-8'
& C:\PlayBall\IsaacLab3\isaaclab.bat -p scripts/replay_so101_recorded_usd.py --frames $frames --label "V8 learned wait: $Policy / $Condition | kicks at 8s and 18s" --samples-only --visualizer kit --view $View
