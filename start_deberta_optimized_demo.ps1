$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$reportPath = 'training_runs\deberta_voice_run1\optimized\verification.json'
$verifiedOptimization = Get-Content -LiteralPath $reportPath -Raw | ConvertFrom-Json
if ($verifiedOptimization.selected_backend -ne 'onnx_fp32' -or -not $verifiedOptimization.eligibility.onnx_fp32) {
    throw 'The ONNX FP32 model was not selected by the verification report.'
}
# INT8 was rejected due to accuracy regression. Use the verified FP32 export.
$env:GUARDRAIL_MODEL = 'nli-deberta-finetuned-onnx'
& (Join-Path $PSScriptRoot 'venv\Scripts\python.exe') -m uvicorn app:app
if ($LASTEXITCODE -ne 0) { throw 'Server stopped with an error. Read the message above.' }
