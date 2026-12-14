$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
# Experimental training only; never changes the Docker/demo model.
& (Join-Path $PSScriptRoot 'venv\Scripts\python.exe') train_nli.py `
    --source training_runs/deberta_hard_meaning_pilot_run1/model `
    --train training_data/broader_numeric_mix_v1/train.jsonl `
    --validation training_data/broader_numeric_mix_v1/validation.jsonl `
    --paraphrase-validation training_data/broader_numeric_mix_v1/paraphrase_validation.jsonl `
    --test training_data/broader_numeric_mix_v1/test.jsonl `
    --teacher-scores training_data/broader_numeric_mix_v1/pretrained_teacher_logits.json `
    --distillation-weight 1 --distillation-temperature 2 `
    --focus-training training_data/broader_numeric_mix_v1/focus_training.jsonl `
    --focus-weight 0.5 --focus-every 2 --train-last-layers 2 `
    --output training_runs/deberta_broader_numbers_run1 `
    --epochs 1 --lr 0.000002 --batch-size 4 --seed 42 `
    --max-steps-per-epoch 240 --eval-every-steps 60 --no-save-candidates --skip-test
if ($LASTEXITCODE -ne 0) { throw 'Training did not complete. Read the message above.' }
