$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
# Experimental run only. The Docker/demo model is not replaced.
& (Join-Path $PSScriptRoot 'venv\Scripts\python.exe') train_nli.py `
    --source training_runs/deberta_hard_meaning_pilot_run1/model `
    --train training_data/music_lecture_mix_v1/train.jsonl `
    --validation training_data/music_lecture_mix_v1/validation.jsonl `
    --paraphrase-validation training_data/music_lecture_mix_v1/paraphrase_validation.jsonl `
    --test training_data/music_lecture_mix_v1/test.jsonl `
    --teacher-scores training_data/music_lecture_mix_v1/pretrained_teacher_logits.json `
    --distillation-weight 1 --distillation-temperature 2 `
    --train-last-layers 2 `
    --output training_runs/deberta_music_lecture_run1 `
    --epochs 1 --lr 0.000001 --batch-size 4 --seed 42 `
    --eval-every-steps 100 --no-save-candidates --skip-test
if ($LASTEXITCODE -ne 0) { throw 'Training did not complete. Read the message above.' }
