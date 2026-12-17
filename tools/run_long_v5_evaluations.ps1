param([Parameter(Mandatory=$true)][string]$Candidate)
$ErrorActionPreference = 'Stop'
Set-Location 'C:\PlayBall\rebot-b601-pingpong'
$baseline='logs/rsl_rl/so101_real_response_settling_v3/2026-12-16_13-41-46_braking_precise_center/model_500.pt'
$old='output/real_actuator_fit_20261216/fit.json'
$mixed='output/long_real_actuator_fit_20261216/mixed_j4old_j5long.json'
$cases=@(
    @{Name='old_nominal'; Profile='nominal'; Fit=$old},
    @{Name='long_j5_nominal'; Profile='nominal'; Fit=$mixed},
    @{Name='long_j5_high'; Profile='response_high'; Fit=$mixed},
    @{Name='long_j5_combined'; Profile='combined'; Fit=$mixed}
)
foreach($policy in @(@{Name='baseline'; Checkpoint=$baseline},@{Name='candidate'; Checkpoint=$Candidate})) {
    foreach($case in $cases) {
        $run="logs/validation/long_v5_eval_20261216/$($policy.Name)_raw/$($case.Name)"
        $console="logs/validation/long_v5_$($policy.Name)_$($case.Name).console.txt"
        & C:\PlayBall\IsaacLab3\isaaclab.bat -p scripts/evaluate_so101_real_response.py --checkpoint $policy.Checkpoint --profiles $case.Profile --response-fit-path $case.Fit --num_envs 11 --seconds 30 --start-set extended --seed 20261216 --output $run --visualizer none *> $console
        if($LASTEXITCODE -ne 0){throw "Evaluation failed: $console"}
        $dest="logs/validation/long_v5_eval_20261216/$($policy.Name)/$($case.Name)"
        New-Item -ItemType Directory -Force -Path $dest | Out-Null
        Copy-Item -LiteralPath "$run/$($case.Profile)/summary.json" -Destination "$dest/summary.json"
        Copy-Item -LiteralPath "$run/$($case.Profile)/frames.jsonl" -Destination "$dest/frames.jsonl"
        Write-Output "Completed $($policy.Name) $($case.Name)"
    }
}
& C:\PlayBall\IsaacLab3\env_isaaclab\Scripts\python.exe tools/report_so101_long_training.py --baseline logs/validation/long_v5_eval_20261216/baseline --candidate logs/validation/long_v5_eval_20261216/candidate --output output/long_v5_evaluation_20261216
if($LASTEXITCODE -ne 0){throw 'Paired report validation failed'}
