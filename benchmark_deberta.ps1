$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$env:HF_HUB_DISABLE_XET = '1'
$env:HF_HUB_DOWNLOAD_TIMEOUT = '120'
& (Join-Path $PSScriptRoot 'venv\Scripts\python.exe') benchmark_nli_backbone.py --allow-download
if ($LASTEXITCODE -ne 0) {
    throw 'Benchmark incomplete. If the download failed, retry when the connection is stable. No serving model was changed.'
}
