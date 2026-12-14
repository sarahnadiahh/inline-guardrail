$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
# Begin from the prior ANLI checkpoint, not the rejected targeted run.
& (Join-Path $PSScriptRoot 'venv\Scripts\python.exe') train_nli.py `
    --source training_runs/anli_r1_4500_run2/candidate_epoch_1 `
    --train training_data/anli_roles_4500_draft/train.jsonl `
    --validation training_data/anli_roles_4500_draft/validation.jsonl `
    --test training_data/anli_roles_4500_draft/test.jsonl `
    --output training_runs/anli_roles_ranking_run1 `
    --epochs 1 `
    --lr 0.000001 `
    --batch-size 4 `
    --ranking-weight 0.5 `
    --ranking-every 4 `
    --seed 42 `
    --skip-test
if ($LASTEXITCODE -ne 0) { throw 'Training did not complete. Read the error above.' }
