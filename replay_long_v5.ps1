param(
    [ValidateSet('baseline','candidate')][string]$Policy='candidate',
    [ValidateSet('old_nominal','long_j5_nominal','long_j5_high','long_j5_combined')][string]$Condition='long_j5_nominal',
    [ValidateSet('top','side','perspective')][string]$View='top'
)
$ErrorActionPreference='Stop'
Set-Location $PSScriptRoot
$root="logs/validation/long_v5_eval_20261216/$Policy/$Condition"
$s=Get-Content -LiteralPath "$root/summary.json" -Raw | ConvertFrom-Json
$stable=@($s.final_stable_one_second | Where-Object {$_}).Count
$label="$Policy $Condition - 30s - stable $stable/11 - simulation only"
& C:\PlayBall\IsaacLab3\isaaclab.bat -p scripts/replay_so101_recorded_usd.py --frames "$root/frames.jsonl" --label $label --samples-only --visualizer kit --view $View
if($LASTEXITCODE -ne 0){throw 'Replay exited with an error.'}
