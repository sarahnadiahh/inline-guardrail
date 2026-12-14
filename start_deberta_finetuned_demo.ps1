$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
# Selected step-375 checkpoint, evaluated at fixed PASS threshold .50.
$env:GUARDRAIL_MODEL = 'nli-deberta-finetuned'
& (Join-Path $PSScriptRoot 'venv\Scripts\python.exe') -m uvicorn app:app
if ($LASTEXITCODE -ne 0) { throw 'Server stopped with an error. Read the message above.' }
