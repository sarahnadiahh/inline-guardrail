$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$pythonPath = Join-Path $PSScriptRoot 'venv\Scripts\python.exe'
$modelFolder = Join-Path $PSScriptRoot 'training_runs\deberta_voice_run1\optimized'
foreach ($required in @($pythonPath, (Join-Path $modelFolder 'deberta_fp32.onnx'), (Join-Path $modelFolder 'tokenizer.json'), (Join-Path $modelFolder 'tokenizer_config.json'), (Join-Path $modelFolder 'verification.json'))) {
    if (-not (Test-Path -LiteralPath $required -PathType Leaf)) {
        throw "Required demo file missing: $required. Follow the model/setup steps in README."
    }
}
$reportPath = 'training_runs\deberta_voice_run1\optimized\verification.json'
$verifiedOptimization = Get-Content -LiteralPath $reportPath -Raw | ConvertFrom-Json
if ($verifiedOptimization.selected_backend -ne 'onnx_fp32' -or -not $verifiedOptimization.eligibility.onnx_fp32) {
    throw 'The ONNX FP32 model was not selected by the verification report.'
}
# INT8 was rejected due to accuracy regression. Use the verified FP32 export.
$env:GUARDRAIL_MODEL = 'nli-deberta-finetuned-onnx'
$env:MODEL_DIR = $modelFolder
$env:ONNX_PATH = Join-Path $modelFolder 'deberta_fp32.onnx'
$env:ORT_THREADS = '4'
Write-Output 'Starting local demo at http://127.0.0.1:8000/ . Wait for Application startup complete.'
& $pythonPath -m uvicorn app:app --host 127.0.0.1 --port 8000
if ($LASTEXITCODE -ne 0) { throw 'Server stopped with an error. Read the message above.' }
