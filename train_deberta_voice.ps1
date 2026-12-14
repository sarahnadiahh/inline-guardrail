$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
# Add explicit voice examples while keeping the prior preservation settings,
# fixed .50 selection threshold, and expanded development checks unchanged.
& (Join-Path $PSScriptRoot 'venv\Scripts\python.exe') train_nli.py `
    --source cross-encoder/nli-deberta-v3-small `
    --train training_data/deberta_voice_mix/train.jsonl `
    --validation training_data/deberta_voice_mix/validation.jsonl `
    --paraphrase-validation training_data/deberta_voice_mix/paraphrase_validation.jsonl `
    --test training_data/deberta_voice_mix/test.jsonl `
    --teacher-scores training_data/deberta_voice_mix/pretrained_teacher_logits.json `
    --distillation-weight 1 `
    --distillation-temperature 2 `
    --output training_runs/deberta_voice_run1 `
    --epochs 1 `
    --lr 0.000001 `
    --batch-size 4 `
    --eval-every-steps 75 `
    --seed 42 `
    --no-save-candidates `
    --skip-test
if ($LASTEXITCODE -ne 0) { throw 'Training did not complete. Read the message above.' }
