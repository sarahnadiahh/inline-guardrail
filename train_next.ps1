$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$pythonPath = Join-Path $PSScriptRoot 'venv\Scripts\python.exe'
$checkpointPath = Join-Path $PSScriptRoot 'training_runs\anli_r1_run3\model'
if (-not (Test-Path -LiteralPath (Join-Path $checkpointPath 'model.safetensors'))) {
    throw 'The retained anli_r1_run3 model is missing. Restore it before continuing.'
}
& $pythonPath train_nli.py `
    --source $checkpointPath `
    --train training_data/anli_roles_v2/train.jsonl `
    --validation training_data/anli_roles_v2/validation.jsonl `
    --test training_data/anli_roles_v2/test.jsonl `
    --output training_runs/anli_roles_v2_continue_run1 `
    --epochs 1 `
    --lr 0.000001 `
    --batch-size 4 `
    --skip-test `
    --no-save-candidates
if ($LASTEXITCODE -ne 0) { throw 'Training did not complete. Read the error above.' }
