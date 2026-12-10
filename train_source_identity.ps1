$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
# One predeclared pilot; existing demo checkpoint and reserved diagnostics untouched.
& (Join-Path $PSScriptRoot 'venv\Scripts\python.exe') train_nli.py `
    --source training_runs/deberta_lecture_domain_run1/model `
    --train training_data/source_identity_mix_v1/train.jsonl `
    --validation training_data/source_identity_mix_v1/validation.jsonl `
    --paraphrase-validation training_data/source_identity_mix_v1/paraphrase_validation.jsonl `
    --test training_data/source_identity_mix_v1/test.jsonl `
    --teacher-scores training_data/source_identity_mix_v1/pretrained_teacher_logits.json `
    --distillation-weight 1 `
    --distillation-temperature 2 `
    --train-last-layers 2 `
    --output training_runs/deberta_identity_pilot_run1 `
    --epochs 1 `
    --lr 0.000001 `
    --batch-size 4 `
    --eval-every-steps 75 `
    --seed 42 `
    --no-save-candidates `
    --skip-test
if ($LASTEXITCODE -ne 0) { throw 'Training did not complete. Read the message above.' }
