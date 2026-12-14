"""Password-protected entry point. Bind to loopback and expose only via HTTPS tunnel."""
import json
import os
from pathlib import Path

from demo_access import DemoAccessMiddleware

credentials=Path(__file__).resolve().parent/'.local-share/access.json'
if not credentials.is_file():
    raise RuntimeError('Create .local-share/access.json before starting shared_demo.')
settings=json.loads(credentials.read_text(encoding='utf-8-sig'))
if not isinstance(settings.get('username'),str) or not isinstance(settings.get('password'),str) or len(settings['password'])<16:
    raise RuntimeError('Invalid shared-demo credentials.')
os.environ['GUARDRAIL_MODEL']='nli-deberta-finetuned-onnx'
from app import app

app.add_middleware(DemoAccessMiddleware,username=settings['username'],password=settings['password'])
