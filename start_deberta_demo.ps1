$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
# Uses the pretrained alternative cached by benchmark_deberta.ps1; no download.
$env:GUARDRAIL_MODEL = 'nli-deberta'
& (Join-Path $PSScriptRoot 'venv\Scripts\python.exe') -m uvicorn app:app
if ($LASTEXITCODE -ne 0) { throw 'Server stopped with an error. Read the message above.' }
