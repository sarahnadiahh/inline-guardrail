$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
docker compose -f docker-compose.yml up -d --no-build --no-deps guardrail-api
if ($LASTEXITCODE -ne 0) { throw 'Default demo failed to start.' }
