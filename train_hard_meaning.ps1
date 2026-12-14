$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
# One focused pilot; never replaces the Docker/demo checkpoint.
& (Join-Path $PSScriptRoot 'venv\Scripts\python.exe') train_nli.py `
    --source training_runs/deberta_lecture_domain_run1/model `
    --train training_data/hard_meaning_mix_v1/train.jsonl `
    --validation training_data/hard_meaning_mix_v1/validation.jsonl `
    --paraphrase-validation training_data/hard_meaning_mix_v1/paraphrase_validation.jsonl `
    --test training_data/hard_meaning_mix_v1/test.jsonl `
    --teacher-scores training_data/hard_meaning_mix_v1/pretrained_teacher_logits.json `
    --distillation-weight 1 --distillation-temperature 2 `
    --focus-training training_data/hard_meaning_mix_v1/focus_training.jsonl `
    --focus-weight 0.5 --focus-every 4 `
    --train-last-layers 2 `
    --output training_runs/deberta_hard_meaning_pilot_run1 `
    --epochs 1 --lr 0.000001 --batch-size 4 --seed 42 `
    --eval-every-steps 75 --no-save-candidates --skip-test
if ($LASTEXITCODE -ne 0) { throw 'Training did not complete. Read the message above.' }
