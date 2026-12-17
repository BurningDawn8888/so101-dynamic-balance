$ErrorActionPreference='Stop'
Set-Location 'C:\PlayBall\rebot-b601-pingpong'
$env:PYTHONIOENCODING='utf-8'
$run = Get-ChildItem logs/rsl_rl/so101_center_curriculum_v4 -Directory | Sort-Object LastWriteTime -Descending | Select-Object -First 1
$checkpoint = Join-Path $run.FullName 'model_399.pt'
if (-not (Test-Path -LiteralPath $checkpoint)) { throw 'Final curriculum checkpoint absent' }
$evalRoot='logs/validation/center_curriculum_v4_20261216'
foreach ($profile in @('ideal','nominal','response_low','response_high','combined')) {
 & C:\PlayBall\IsaacLab3\isaaclab.bat -p scripts/evaluate_so101_real_response.py --checkpoint $checkpoint --profiles $profile --output $evalRoot --visualizer none *> "logs/validation/center_curriculum_v4_eval_$profile.txt"
 if ($LASTEXITCODE -ne 0) { throw "Evaluation failed $profile" }
}
& C:\PlayBall\IsaacLab3\env_isaaclab\Scripts\python.exe tools/compare_so101_response_policies.py --baseline logs/validation/real_response_new_20261216 --candidate $evalRoot --output output/center_curriculum_v4_comparison_20261216
if ($LASTEXITCODE -ne 0) { throw 'Comparison failed' }
& C:\PlayBall\IsaacLab3\env_isaaclab\Scripts\python.exe tools/report_so101_settling.py --baseline logs/validation/real_response_new_20261216 --candidate $evalRoot --output output/center_curriculum_v4_comparison_20261216
if ($LASTEXITCODE -ne 0) { throw 'Settling report failed' }
$oldCheckpoint='logs/rsl_rl/so101_real_response_settling_v3/2026-12-16_13-41-46_braking_precise_center/model_500.pt'
foreach ($profile in @('ideal','response_low','response_high','combined')) {
 & C:\PlayBall\IsaacLab3\isaaclab.bat -p scripts/evaluate_so101_real_response.py --checkpoint $oldCheckpoint --profiles $profile --output logs/validation/settling_v3_intermediate500 --visualizer none *> "logs/validation/settling_v3_model500_eval_$profile.txt"
 if ($LASTEXITCODE -ne 0) { throw "Model500 evaluation failed $profile" }
}
& C:\PlayBall\IsaacLab3\env_isaaclab\Scripts\python.exe tools/compare_so101_response_policies.py --baseline logs/validation/real_response_new_20261216 --candidate logs/validation/settling_v3_intermediate500 --output output/settling_v3_model500_comparison_20261216
if ($LASTEXITCODE -ne 0) { throw 'Model500 comparison failed' }
