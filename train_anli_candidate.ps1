$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$pythonPath = Join-Path $PSScriptRoot 'venv\Scripts\python.exe'
# Reproduce the 4,500-example run, retaining its single experimental checkpoint.
# Candidate retention does not activate the checkpoint or change API thresholds.
& $pythonPath train_nli.py `
    --source cross-encoder/nli-distilroberta-base `
    --train training_data/anli_r1_4500/train.jsonl `
    --validation training_data/anli_r1_4500/validation.jsonl `
    --test training_data/anli_r1_4500/test.jsonl `
    --output training_runs/anli_r1_4500_run2 `
    --epochs 1 `
    --lr 0.000005 `
    --batch-size 4 `
    --seed 42 `
    --skip-test
if ($LASTEXITCODE -ne 0) { throw 'Training did not complete. Read the error above.' }
