$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$pythonPath = Join-Path $PSScriptRoot 'venv\Scripts\python.exe'
$datasetPath = Join-Path $PSScriptRoot 'training_data\anli_roles_4500_draft'
$reviews = Import-Csv -LiteralPath (Join-Path $datasetPath 'template_review.csv')
if ($reviews.Count -ne 48 -or @($reviews | Where-Object { $_.human_reviewed.Trim() -ine 'TRUE' }).Count -gt 0) {
    throw 'Complete the 48 representative template reviews before training.'
}
$checkpointPath = Join-Path $PSScriptRoot 'training_runs\anli_r1_4500_run2\candidate_epoch_1'
if (-not (Test-Path -LiteralPath (Join-Path $checkpointPath 'model.safetensors'))) {
    throw 'The retained ANLI candidate checkpoint is missing.'
}
# Continue from FP32 weights. Keep experimental weights even if default .50
# selection fails; later compare at the pre-existing .55 threshold without
# tuning on the reviewed diagnostic examples or reusing test results for tuning.
& $pythonPath train_nli.py `
    --source $checkpointPath `
    --train training_data/anli_roles_4500_draft/train.jsonl `
    --validation training_data/anli_roles_4500_draft/validation.jsonl `
    --test training_data/anli_roles_4500_draft/test.jsonl `
    --output training_runs/anli_roles_4500_targeted_run1 `
    --epochs 1 `
    --lr 0.000001 `
    --batch-size 4 `
    --seed 42 `
    --skip-test
if ($LASTEXITCODE -ne 0) { throw 'Training did not complete. Read the error above.' }
