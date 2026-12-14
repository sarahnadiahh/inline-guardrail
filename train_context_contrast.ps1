$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
# Bounded experimental pilot; keeps the existing Docker/demo model unchanged.
& (Join-Path $PSScriptRoot 'venv\Scripts\python.exe') train_nli.py `
    --source training_runs/deberta_hard_meaning_pilot_run1/model `
    --train training_data/context_contrast_mix_v1/train.jsonl `
    --validation training_data/context_contrast_mix_v1/validation.jsonl `
    --paraphrase-validation training_data/context_contrast_mix_v1/paraphrase_validation.jsonl `
    --test training_data/context_contrast_mix_v1/test.jsonl `
    --teacher-scores training_data/context_contrast_mix_v1/pretrained_teacher_logits.json `
    --distillation-weight 1 --distillation-temperature 2 `
    --context-contrasts training_data/context_contrast_mix_v1/context_contrasts.jsonl `
    --context-contrast-weight 0.5 --context-contrast-margin 0.2 --context-contrast-every 1 `
    --train-last-layers 2 --epochs 1 --max-steps-per-epoch 120 `
    --lr 0.000002 --batch-size 4 --seed 42 --eval-every-steps 24 `
    --output training_runs/deberta_context_contrast_pilot_run1 `
    --no-save-candidates --skip-test
if ($LASTEXITCODE -ne 0) { throw 'Training did not complete. Read the message above.' }
