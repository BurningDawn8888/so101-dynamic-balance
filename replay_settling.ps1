param(
    [ValidateSet('v4','v3_500')][string]$Candidate='v3_500',
    [ValidateSet('ideal','nominal','response_low','response_high','combined')][string]$Profile='nominal',
    [ValidateSet('top','side','perspective')][string]$View='top'
)
$ErrorActionPreference='Stop'
Set-Location $PSScriptRoot
$root=if ($Candidate -eq 'v4') {'logs/validation/center_curriculum_v4_20261216'} else {'logs/validation/settling_v3_intermediate500'}
$frames=Join-Path $root "$Profile/frames.jsonl"
$summary=Join-Path $root "$Profile/summary.json"
if (-not (Test-Path -LiteralPath $frames)) {throw 'Evaluation recording is not ready.'}
$result=Get-Content -LiteralPath $summary -Raw|ConvertFrom-Json
$stable=@($result.final_stable_one_second|Where-Object {$_}).Count
$label="$Candidate $Profile - final stable $stable/8"
& C:\PlayBall\IsaacLab3\isaaclab.bat -p scripts/replay_so101_recorded_usd.py --frames $frames --label $label --samples-only --visualizer kit --view $View
if ($LASTEXITCODE -ne 0) {throw 'Replay exited with an error.'}
