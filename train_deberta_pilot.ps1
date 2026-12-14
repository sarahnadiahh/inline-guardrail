$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
# Fine-tune cached pretrained DeBERTa, retaining its original three-class head.
# Diagnostics/HANS are excluded. Test scoring remains disabled during development.
& (Join-Path $PSScriptRoot 'venv\Scripts\python.exe') train_nli.py `
    --source cross-encoder/nli-deberta-v3-small `
    --train training_data/wanli_hans_pilot/train.jsonl `
    --validation training_data/wanli_hans_pilot/validation.jsonl `
    --test training_data/wanli_hans_pilot/test.jsonl `
    --output training_runs/deberta_wanli_run1 `
    --epochs 1 `
    --lr 0.000001 `
    --batch-size 4 `
    --ranking-weight 0 `
    --pair-classification-weight 0 `
    --seed 42 `
    --reuse-candidate-checkpoint `
    --skip-test
if ($LASTEXITCODE -ne 0) { throw 'Training did not complete. Read the message above.' }
