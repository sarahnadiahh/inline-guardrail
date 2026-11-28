$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
# One fixed pilot from pretrained DeBERTa. No deployment and no test scoring.
& (Join-Path $PSScriptRoot 'venv\Scripts\python.exe') train_nli.py `
    --source cross-encoder/nli-deberta-v3-small `
    --train training_data/lecture_domain_mix_v1/train.jsonl `
    --validation training_data/lecture_domain_mix_v1/validation.jsonl `
    --paraphrase-validation training_data/lecture_domain_mix_v1/paraphrase_validation.jsonl `
    --test training_data/lecture_domain_mix_v1/test.jsonl `
    --teacher-scores training_data/lecture_domain_mix_v1/pretrained_teacher_logits.json `
    --distillation-weight 1 `
    --distillation-temperature 2 `
    --output training_runs/deberta_lecture_domain_run1 `
    --epochs 1 `
    --lr 0.000001 `
    --batch-size 4 `
    --eval-every-steps 75 `
    --seed 42 `
    --no-save-candidates `
    --skip-test
if ($LASTEXITCODE -ne 0) { throw 'Training did not complete. Read the message above.' }
