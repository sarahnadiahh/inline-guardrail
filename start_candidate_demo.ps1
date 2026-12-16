$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
& (Join-Path $PSScriptRoot 'venv\Scripts\python.exe') -c "import hashlib,json; from pathlib import Path; p=Path('training_runs/deberta_anli_replay_retained_run1/optimized'); v=json.loads((p/'verification.json').read_text()); assert v['threshold']==.5; assert not any(r['decision_changes'] for r in v['prediction_parity']); assert hashlib.sha256((p/'deberta_fp32.onnx').read_bytes()).hexdigest()==v['onnx_sha256']; print('Experimental candidate export verified.')"
if ($LASTEXITCODE -ne 0) { throw 'Candidate verification failed.' }
docker compose -f docker-compose.yml -f docker-compose.candidate.yml up -d --no-build --no-deps guardrail-api
if ($LASTEXITCODE -ne 0) { throw 'Candidate demo failed to start.' }
