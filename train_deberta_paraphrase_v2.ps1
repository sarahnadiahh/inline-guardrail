$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
# Same training settings as the prior guarded run; only audited training labels
# and the excluded ambiguous pair change. The pretrained source stays intact.
& (Join-Path $PSScriptRoot 'venv\Scripts\python.exe') train_nli.py `
    --source cross-encoder/nli-deberta-v3-small `
    --train training_data/deberta_paraphrase_mix_v2/train.jsonl `
    --validation training_data/deberta_paraphrase_mix_v2/validation.jsonl `
    --paraphrase-validation training_data/deberta_paraphrase_mix_v2/paraphrase_validation.jsonl `
    --test training_data/deberta_paraphrase_mix_v2/test.jsonl `
    --output training_runs/deberta_paraphrase_guard_run2 `
    --epochs 1 `
    --lr 0.000001 `
    --batch-size 4 `
    --eval-every-steps 75 `
    --seed 42 `
    --no-save-candidates `
    --skip-test
if ($LASTEXITCODE -ne 0) { throw 'Training did not complete. Read the message above.' }
