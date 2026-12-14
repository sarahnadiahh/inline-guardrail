$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
if (-not (Test-Path -LiteralPath 'training_data\deberta_paraphrase_mix_v2\pretrained_teacher_logits.json')) {
    throw 'Run prepare_deberta_preservation.py first to cache pretrained predictions.'
}
& (Join-Path $PSScriptRoot 'venv\Scripts\python.exe') train_nli.py `
    --source cross-encoder/nli-deberta-v3-small `
    --train training_data/deberta_paraphrase_mix_v2/train.jsonl `
    --validation training_data/deberta_paraphrase_mix_v2/validation.jsonl `
    --paraphrase-validation training_data/deberta_paraphrase_mix_v2/expanded_paraphrase_validation.jsonl `
    --test training_data/deberta_paraphrase_mix_v2/test.jsonl `
    --teacher-scores training_data/deberta_paraphrase_mix_v2/pretrained_teacher_logits.json `
    --distillation-weight 1 `
    --distillation-temperature 2 `
    --output training_runs/deberta_preservation_run1 `
    --epochs 1 `
    --lr 0.000001 `
    --batch-size 4 `
    --eval-every-steps 75 `
    --seed 42 `
    --no-save-candidates `
    --skip-test
if ($LASTEXITCODE -ne 0) { throw 'Training did not complete. Read the message above.' }
