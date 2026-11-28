$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$reviews = Import-Csv -LiteralPath 'training_data\anli_roles_paraphrase_draft\template_review.csv'
if ($reviews.Count -ne 9 -or @($reviews | Where-Object { $_.human_reviewed.Trim() -ine 'TRUE' }).Count -gt 0) {
    throw 'Complete all nine representative template reviews first.'
}
# Start from the original ANLI candidate, not either rejected role checkpoint.
& (Join-Path $PSScriptRoot 'venv\Scripts\python.exe') train_nli.py `
    --source training_runs/anli_r1_4500_run2/candidate_epoch_1 `
    --train training_data/anli_roles_paraphrase_draft/train.jsonl `
    --validation training_data/anli_roles_paraphrase_draft/validation.jsonl `
    --test training_data/anli_roles_paraphrase_draft/test.jsonl `
    --output training_runs/anli_roles_paraphrase_run1 `
    --epochs 1 `
    --lr 0.000001 `
    --batch-size 4 `
    --ranking-weight 0.25 `
    --pair-classification-weight 0.5 `
    --ranking-every 4 `
    --seed 42 `
    --skip-test
if ($LASTEXITCODE -ne 0) { throw 'Training did not complete. Read the error above.' }
