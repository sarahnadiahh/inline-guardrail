"""One frozen-candidate paired test on reviewed reserved lecture passages."""
import csv
import json
import math
import hashlib
from pathlib import Path
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification


def sha(path):
 digest=hashlib.sha256()
 with path.open('rb') as stream:
  for chunk in iter(lambda:stream.read(1024*1024),b''):digest.update(chunk)
 return digest.hexdigest()


@torch.inference_mode()
def predict_scores(folder,pairs,batch_size):
 tokenizer=AutoTokenizer.from_pretrained(folder,local_files_only=True)
 model=AutoModelForSequenceClassification.from_pretrained(folder,local_files_only=True).float().eval()
 labels=model.config.id2label
 index=next(int(i) for i,label in labels.items() if label.lower()=='entailment')
 scores=[]
 for start in range(0,len(pairs),batch_size):
  batch=pairs[start:start+batch_size]
  encoded=tokenizer([r['evidence'] for r in batch],[r['claim'] for r in batch],padding=True,truncation=False,return_tensors='pt')
  if encoded['input_ids'].shape[1]>512:raise ValueError('Overlength pair.')
  scores.extend(model(**encoded).logits.softmax(-1)[:,index].tolist())
 return np.array(scores),{'id2label':labels,'pass_idx':index}


def compute_metrics(gold,scores):
 pred=(scores>=.5).astype(int)
 tp=int(np.sum((gold==1)&(pred==1)));tn=int(np.sum((gold==0)&(pred==0)))
 fp=int(np.sum((gold==0)&(pred==1)));fn=int(np.sum((gold==1)&(pred==0)))
 return {'correct':tp+tn,'total':len(gold),'accuracy':float(np.mean(gold==pred)),
  'macro_f1':(2*tp/(2*tp+fp+fn)+2*tn/(2*tn+fp+fn))/2,
  'pass_recall':tp/(tp+fn),'block_recall':tn/(tn+fp),'false_pass':fp,'false_block':fn}


def review(folder,partition):
 draft={r['id']:r for r in map(json.loads,(folder/'draft.jsonl').read_text(encoding='utf-8').splitlines())}
 rows=list(csv.DictReader((folder/'review.csv').open(encoding='utf-8-sig',newline='')))
 if len(rows)!=len(draft) or {r['id'] for r in rows}!=set(draft):raise ValueError('Missing or duplicate review IDs.')
 approved=[];changes=[];excluded=[]
 for row in rows:
  original=draft[row['id']]
  if row['human_reviewed'].strip().lower()!='true':raise ValueError('Human review incomplete.')
  for field in ['partition','filename','source_sha256','group','family','purpose']:
   if row[field]!=original[field]:raise ValueError('Review provenance changed: '+field)
  if row['partition']!=partition:raise ValueError('Wrong partition.')
  decision=row['review_decision'].strip().lower()
  if decision not in ('','keep','change','exclude'):raise ValueError('Unknown review decision.')
  edits={k:{'before':original[k],'after':row[k]} for k in ['context','response','nli_label','page'] if str(original[k])!=row[k]}
  if edits and (decision!='change' or not row['notes'].strip()):raise ValueError('Explain edits and mark change.')
  if decision=='exclude':
   if not row['notes'].strip():raise ValueError('Explain exclusion.')
   excluded.append(row['id']);continue
  if row['extraction_ok'].strip().lower()!='true':raise ValueError('Extraction review incomplete.')
  if row['nli_label'] not in ('entailment','contradiction','neutral'):raise ValueError('Invalid label.')
  row['page']=int(row['page']);row['human_reviewed']=row['extraction_ok']=True
  approved.append(row)
  if edits:changes.append({'id':row['id'],'edits':edits})
 payload=''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in approved)
 target=folder/'reviewed.jsonl'
 if target.exists() and target.read_text(encoding='utf-8')!=payload:raise ValueError('Frozen labels changed.')
 return approved,payload,{'approved':len(approved),'changes':changes,'excluded':excluded,
  'review_sha256':sha(folder/'review.csv'),'frozen_sha256':hashlib.sha256(payload.encode()).hexdigest()}

ROOT=Path(__file__).resolve().parent
DATA=ROOT/'training_data/reserved_lecture_test_20261216'
OUT=ROOT/'training_runs/reserved_lecture_transfer_20261216'


def main():
 if OUT.exists():raise ValueError('Final test already run. Preserve results; do not tune and rescore as untouched.')
 protocol=json.loads((DATA/'protocol.json').read_text())
 fine=ROOT/protocol['candidate_path']
 baseline=Path.home()/'.cache/huggingface/hub/models--cross-encoder--nli-deberta-v3-small/snapshots'/protocol['baseline_revision']
 if sha(fine/'model.safetensors')!=protocol['candidate_sha256']:raise ValueError('Frozen candidate changed.')
 if sha(baseline/'model.safetensors')!=protocol['baseline_sha256']:raise ValueError('Frozen baseline changed.')
 for source in protocol['sources']:
  if sha(Path(source['path']))!=source['sha256']:raise ValueError('PDF changed.')
 rows,payload,confirmation=review(DATA,'test')
 for r in rows:
  source=next(s for s in protocol['sources'] if s['filename']==r['filename'])
  pages=json.loads((DATA/f'{source["id"]}_pages.json').read_text(encoding='utf-8'))
  if ' '.join(r['context'].split()) not in ' '.join(pages[r['page']-1]['text'].split()):
   raise ValueError('Reviewed context is not literal on cited page: '+r['id'])
 if len({(r['context'],r['response']) for r in rows})!=len(rows):raise ValueError('Duplicate pairs.')
 tokenizers=[AutoTokenizer.from_pretrained(str(p),local_files_only=True) for p in [baseline,fine]]
 for r in rows:
  ids=[t(r['context'],r['response'],truncation=False)['input_ids'] for t in tokenizers]
  if ids[0]!=ids[1]:raise ValueError('Tokenization differs; investigate before paired scoring.')
  if len(ids[0])>512:raise ValueError('Overlength input; never truncate final-test evidence.')
 (DATA/'reviewed.jsonl').write_text(payload,encoding='utf-8')
 (DATA/'review_confirmation.json').write_text(json.dumps(confirmation,indent=2),encoding='utf-8')
 # Freeze labels on disk before either set of predictions is generated.
 OUT.mkdir(parents=True)
 (OUT/'frozen_inputs.json').write_text(json.dumps({'protocol_sha256':sha(DATA/'protocol.json'),
  'reviewed_sha256':sha(DATA/'reviewed.jsonl'),'review':confirmation},indent=2),encoding='utf-8')
 gold=np.array([int(r['nli_label']=='entailment') for r in rows])
 pairs=[{'evidence':r['context'],'claim':r['response']} for r in rows]
 torch.set_num_threads(2);scores={};metadata={};metrics={}
 for name,folder in [('pretrained',baseline),('candidate',fine)]:
  print('Evaluating frozen',name,len(rows),'pairs...',flush=True)
  scores[name],metadata[name]=predict_scores(str(folder),pairs,batch_size=4)
  metrics[name]=compute_metrics(gold,scores[name])
  print(name,metrics[name],flush=True)
 results=[]
 for i,r in enumerate(rows):
  a=float(scores['pretrained'][i]);b=float(scores['candidate'][i]);ac=(a>=.5)==bool(gold[i]);bc=(b>=.5)==bool(gold[i])
  results.append({'id':r['id'],'filename':r['filename'],'page':r['page'],'family':r['family'],
   'expected':'PASS' if gold[i] else 'BLOCK','nli_label':r['nli_label'],'claim':r['response'],
   'pretrained_score':a,'candidate_score':b,'pretrained_verdict':'PASS' if a>=.5 else 'BLOCK',
   'candidate_verdict':'PASS' if b>=.5 else 'BLOCK',
   'paired_change':'gain' if bc and not ac else 'regression' if ac and not bc else 'unchanged'})
 documents={}
 for filename in sorted({r['filename'] for r in rows}):
  ix=[i for i,r in enumerate(rows) if r['filename']==filename]
  documents[filename]={name:compute_metrics(gold[ix],probs[ix]) for name,probs in scores.items()}
 gains=[r['id'] for r in results if r['paired_change']=='gain'];losses=[r['id'] for r in results if r['paired_change']=='regression']
 discordant=len(gains)+len(losses)
 pvalue=min(1.,2*sum(math.comb(discordant,k) for k in range(min(len(gains),len(losses))+1))*2.**(-discordant)) if discordant else 1.
 report={'scope':'First paired scoring of the frozen candidate on locally reviewed passages from two reserved lecture documents. Supplied-evidence classifier test, not full-PDF retrieval or generation.',
  'protocol':protocol,'reviewed_sha256':sha(DATA/'reviewed.jsonl'),'threshold':.5,'metrics':metrics,
  'per_document':documents,'metadata':metadata,'paired_gains':gains,'paired_regressions':losses,
  'descriptive_exact_mcnemar_p':pvalue,'statistical_limit':'Pairs share passage families and only two source documents. Pair-level McNemar treats observations as independent; this assumption is limited here. Do not treat its p-value as proof of broad superiority.',
  'prior_limit':'Candidate failed the primary ANLI BLOCK-recall criterion. New-document lecture results must be reported alongside that trade-off. Same music course and recurring composers limit topic independence.',
  'deployed':False,'results':results}
 (OUT/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
 with (OUT/'per_example.csv').open('w',encoding='utf-8-sig',newline='') as stream:
  writer=csv.DictWriter(stream,fieldnames=list(results[0]));writer.writeheader();writer.writerows(results)
 lines=['# Frozen candidate: reserved lecture transfer test','',report['scope'],'',
  '| Model | Correct | Accuracy | Macro-F1 | False PASS | False BLOCK |','|---|---:|---:|---:|---:|---:|']
 for name,m in metrics.items():lines.append(f"| {name} | {m['correct']}/{m['total']} | {m['accuracy']:.1%} | {m['macro_f1']:.4f} | {m['false_pass']} | {m['false_block']} |")
 lines+=['','## Per document','','| Document | Pretrained correct | Candidate correct |','|---|---:|---:|']
 for filename,m in documents.items():lines.append(f"| {filename} | {m['pretrained']['correct']}/{m['pretrained']['total']} | {m['candidate']['correct']}/{m['candidate']['total']} |")
 lines+=['',f'Paired gains: {len(gains)}; regressions: {len(losses)}.',
  '',report['statistical_limit'],'',report['prior_limit'],
  '', 'No thresholds changed, model weights updated or demo deployment performed. This dataset is now observed; further tuning against it makes it development data, not a reusable untouched final test.']
 (OUT/'summary.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
 print('\n'.join(lines),flush=True)


if __name__=='__main__':main()
