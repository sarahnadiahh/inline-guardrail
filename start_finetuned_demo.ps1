$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$env:GUARDRAIL_MODEL = 'nli-finetuned-int8'
& (Join-Path $PSScriptRoot 'venv\Scripts\python.exe') -m uvicorn app:app
if ($LASTEXITCODE -ne 0) { throw 'Server stopped with an error. Read the message above.' }
