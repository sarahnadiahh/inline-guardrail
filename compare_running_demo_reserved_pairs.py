"""Read-only running verifier comparison on already observed, frozen pairs."""
import csv
import json
from pathlib import Path
import requests
import numpy as np
from evaluate_reserved_lecture_transfer import compute_metrics,sha

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'training_runs/current_demo_reserved_comparison_20261216'


def main():
 if OUT.exists():raise ValueError('Preserve completed comparison.')
 prior=json.loads((ROOT/'training_runs/reserved_lecture_transfer_20261216/report.json').read_text(encoding='utf-8'))
 path=ROOT/'training_data/reserved_lecture_test_20261216/reviewed.jsonl'
 if sha(path)!=prior['reviewed_sha256']:raise ValueError('Frozen labels changed.')
 rows=[json.loads(l) for l in path.read_text(encoding='utf-8').splitlines()]
 session=requests.Session();session.trust_env=False
 health=session.get('http://127.0.0.1:8000/health',timeout=10);health.raise_for_status();health=health.json()
 if health.get('pass_threshold')!=.5 or health.get('nli_label_order')!=['contradiction','entailment','neutral']:
  raise ValueError('Unexpected live model mapping/threshold.')
 if not health.get('onnx_path','').endswith('deberta_voice_run1/optimized/deberta_fp32.onnx'):
  raise ValueError('Live checkpoint changed; inspect before comparison.')
 results=[]
 for i,(row,old) in enumerate(zip(rows,prior['results'])):
  if row['id']!=old['id']:raise ValueError('Pair ordering changed.')
  response=session.post('http://127.0.0.1:8000/predict',json={'context':row['context'],'response':row['response']},timeout=60)
  response.raise_for_status();pred=response.json()
  results.append({**old,'demo_score':pred['pass_probability'],'demo_verdict':pred['verdict']})
  if (i+1)%12==0:print('Running demo:',i+1,'/',len(rows),flush=True)
 gold=np.array([int(r['nli_label']=='entailment') for r in rows])
 scores=np.array([r['demo_score'] for r in results])
 metrics={**prior['metrics'],'current_demo':compute_metrics(gold,scores)}
 report={'scope':'Post-hoc third-checkpoint comparison on the already observed, unchanged 48-pair test. No training or threshold tuning. Running /predict verifier receives supplied evidence; full PDF retrieval/generation is not measured.',
  'api_health':health,'metrics':metrics,'frozen_labels_sha256':sha(path),
  'backend_limit':'Pretrained and new candidate scores are archived PyTorch FP32; current demo uses live ONNX FP32. Same threshold and inputs, different execution backend. This comparison does not isolate optimization effects.',
  'results':results,'deployed_model_changed':False}
 OUT.mkdir(parents=True)
 (OUT/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
 with (OUT/'per_example.csv').open('w',encoding='utf-8-sig',newline='') as f:
  writer=csv.DictWriter(f,fieldnames=list(results[0]));writer.writeheader();writer.writerows(results)
 lines=['# Running demo vs frozen model comparison','',report['scope'],'',
  '| Model | Correct | Accuracy | False PASS | False BLOCK |','|---|---:|---:|---:|---:|']
 for name,m in metrics.items():lines.append(f"| {name} | {m['correct']}/{m['total']} | {m['accuracy']:.1%} | {m['false_pass']} | {m['false_block']} |")
 lines+=['',report['backend_limit'],'','Only two related music documents. The new candidate failed its ANLI primary BLOCK-recall criterion. No serving changes.']
 (OUT/'summary.md').write_text('\n'.join(lines)+'\n',encoding='utf-8');print('\n'.join(lines),flush=True)


if __name__=='__main__':main()
