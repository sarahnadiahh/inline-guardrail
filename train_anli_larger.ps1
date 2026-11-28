$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$pythonPath = Join-Path $PSScriptRoot 'venv\Scripts\python.exe'
$datasetPath = Join-Path $PSScriptRoot 'training_data\anli_r1_4500'
if (-not (Test-Path -LiteralPath (Join-Path $datasetPath 'manifest.json'))) {
    throw 'The prepared ANLI 4,500-example dataset is missing.'
}
# Start from the pretrained PyTorch source of nli-fast, not its INT8 ONNX file.
# One epoch; only a checkpoint meeting the validation criteria is retained.
& $pythonPath train_nli.py `
    --source cross-encoder/nli-distilroberta-base `
    --train training_data/anli_r1_4500/train.jsonl `
    --validation training_data/anli_r1_4500/validation.jsonl `
    --test training_data/anli_r1_4500/test.jsonl `
    --output training_runs/anli_r1_4500_run1 `
    --epochs 1 `
    --lr 0.000005 `
    --batch-size 4 `
    --skip-test `
    --no-save-candidates
if ($LASTEXITCODE -ne 0) { throw 'Training did not complete. Read the error above.' }
