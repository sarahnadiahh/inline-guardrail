$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
# Keep pretrained DeBERTa intact. Check within the epoch for a qualifying model
# before the active/passive behavior can regress. Save only the best eligible
# checkpoint, avoiding multiple large candidate copies.
& (Join-Path $PSScriptRoot 'venv\Scripts\python.exe') train_nli.py `
    --source cross-encoder/nli-deberta-v3-small `
    --train training_data/deberta_paraphrase_mix/train.jsonl `
    --validation training_data/deberta_paraphrase_mix/validation.jsonl `
    --paraphrase-validation training_data/deberta_paraphrase_mix/paraphrase_validation.jsonl `
    --test training_data/deberta_paraphrase_mix/test.jsonl `
    --output training_runs/deberta_paraphrase_guard_run1 `
    --epochs 1 `
    --lr 0.000001 `
    --batch-size 4 `
    --eval-every-steps 75 `
    --seed 42 `
    --no-save-candidates `
    --skip-test
if ($LASTEXITCODE -ne 0) { throw 'Training did not complete. Read the message above.' }
