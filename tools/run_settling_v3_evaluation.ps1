$ErrorActionPreference = 'Stop'
Set-Location 'C:\PlayBall\rebot-b601-pingpong'
$env:PYTHONIOENCODING = 'utf-8'
$checkpoint = 'logs/rsl_rl/so101_real_response_settling_v3/2026-12-16_13-41-46_braking_precise_center/model_999.pt'
if (-not (Test-Path -LiteralPath $checkpoint)) { throw 'Training checkpoint is not ready.' }
$evalRoot = 'logs/validation/settling_v3_20261216'
foreach ($profile in @('ideal','nominal','response_low','response_high','combined')) {
    & C:\PlayBall\IsaacLab3\isaaclab.bat -p scripts/evaluate_so101_real_response.py --checkpoint $checkpoint --profiles $profile --output $evalRoot --visualizer none *> "logs/validation/settling_v3_eval_$profile.txt"
    if ($LASTEXITCODE -ne 0) { throw "Evaluation failed: $profile" }
}
& C:\PlayBall\IsaacLab3\env_isaaclab\Scripts\python.exe tools/compare_so101_response_policies.py --baseline logs/validation/real_response_new_20261216 --candidate $evalRoot --output output/settling_v3_comparison_20261216
if ($LASTEXITCODE -ne 0) { throw 'Paired evaluation failed.' }
