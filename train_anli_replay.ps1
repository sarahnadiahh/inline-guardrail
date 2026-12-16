$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
# Public ANLI + ordinary replay + reviewed lectures; no final-test scoring.
& (Join-Path $PSScriptRoot 'venv\Scripts\python.exe') train_nli.py `
    --source cross-encoder/nli-deberta-v3-small `
    --train training_data/anli_replay_pilot_20261216/train.jsonl `
    --validation training_data/anli_replay_pilot_20261216/validation.jsonl `
    --paraphrase-validation training_data/anli_replay_pilot_20261216/paraphrase_validation.jsonl `
    --test training_data/anli_replay_pilot_20261216/test.jsonl `
    --output training_runs/deberta_anli_replay_run1 `
    --epochs 1 --lr 0.000001 --batch-size 4 --seed 42 `
    --train-last-layers 6 --max-steps-per-epoch 240 --eval-every-steps 80 `
    --no-save-candidates --skip-test
if ($LASTEXITCODE -ne 0) { throw 'Training did not complete. Read the error above.' }
