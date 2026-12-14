$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$pythonPath = Join-Path $PSScriptRoot 'venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath 'training_data\wanli_hans_pilot\manifest.json')) {
    throw 'Prepare the WANLI/HANS pilot datasets first.'
}
# Controlled dataset experiment: original pretrained source, ordinary NLI loss.
# HANS is not supplied to the trainer. --skip-test prevents WANLI test scoring.
& $pythonPath train_nli.py `
    --source cross-encoder/nli-distilroberta-base `
    --train training_data/wanli_hans_pilot/train.jsonl `
    --validation training_data/wanli_hans_pilot/validation.jsonl `
    --test training_data/wanli_hans_pilot/test.jsonl `
    --output training_runs/wanli_pilot_run1 `
    --epochs 1 `
    --lr 0.000002 `
    --batch-size 4 `
    --ranking-weight 0 `
    --pair-classification-weight 0 `
    --seed 42 `
    --skip-test
if ($LASTEXITCODE -ne 0) { throw 'Training did not complete. Read the error above.' }
