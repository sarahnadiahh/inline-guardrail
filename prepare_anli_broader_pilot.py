"""Deterministic cached ANLI subset; no scoring, training or PDF test access."""
import csv
import hashlib
import json
import random
import zipfile
from collections import Counter
from pathlib import Path
from train_nli import text_key, audit_splits

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'training_data/anli_broader_pilot_draft_20261216'
ARCHIVE=ROOT/'training_data/_cache/anli_v1.0.zip'
LABEL_MAP={'e':'entailment','c':'contradiction','n':'neutral'}


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
 if OUT.exists():raise ValueError('Preserve prepared dataset and review.')
 # Exact normalized-context exclusion, not a claim of semantic deduplication.
 seen_local=set();scanned=[]
 for path in (ROOT/'training_data').rglob('*.jsonl'):
  if '_cache' in path.parts:continue
  count=0
  for line in path.read_text(encoding='utf-8-sig').splitlines():
   if not line.strip():continue
   row=json.loads(line);context=row.get('context',row.get('premise',row.get('evidence')))
   if isinstance(context,str) and context.strip():seen_local.add(text_key(context));count+=1
  scanned.append({'path':str(path.relative_to(ROOT)),'rows':count,'sha256':sha(path)})
 for path in [ROOT/'heldout_test.jsonl']:
  if path.exists():
   for line in path.read_text(encoding='utf-8-sig').splitlines():
    r=json.loads(line);seen_local.add(text_key(r.get('evidence',r.get('context'))))
 print('Previously used local passage hashes:',len(seen_local),flush=True)
 from transformers import AutoTokenizer
 tokenizer=AutoTokenizer.from_pretrained('cross-encoder/nli-deberta-v3-small',local_files_only=True)
 with zipfile.ZipFile(ARCHIVE) as archive:
  def read(round,split):
   return [json.loads(l) for l in archive.read(f'anli_v1.0/{round}/{split}.jsonl').decode().splitlines() if l.strip()]
  dev={r:read(r,'dev') for r in ['R1','R2','R3']}
  # Only official test premise hashes are used to block training overlap.
  # Test hypotheses, labels and scores are never retained or used for selection.
  test_contexts=set()
  for round in ['R1','R2','R3']:
   for r in read(round,'test'):test_contexts.add(text_key(r['context']))
  dev_contexts={text_key(r['context']) for rows in dev.values() for r in rows}
  blocked_training=seen_local|dev_contexts|test_contexts
  blocked_validation=seen_local|test_contexts
  train_candidates=[]
  for round in ['R1','R2','R3']:
   for row in read(round,'train'):
    if text_key(row['context']) not in blocked_training:
     train_candidates.append((round,row))
  dev_candidates=[(round,row) for round in ['R2','R3'] for row in dev[round]
                  if text_key(row['context']) not in blocked_validation]
 rng=random.Random(42)
 def sample(pool,quota,split):
  pool=sorted(pool,key=lambda item:(item[0],item[1]['uid']));rng.shuffle(pool)
  counts=Counter();used=set();selected=[];overlength=0
  for round,row in pool:
   label=LABEL_MAP.get(row['label']);key=text_key(row['context'])
   if label is None or counts[label]>=quota or key in used:continue
   length=len(tokenizer(row['context'],row['hypothesis'],truncation=False)['input_ids'])
   if length>512:overlength+=1;continue
   selected.append({'id':'anli-'+row['uid'],'group':'anli-premise-'+key,
    'context':row['context'],'response':row['hypothesis'],'nli_label':label,
    'source_dataset':'ANLI v1.0','source_round':round,'source_split':split,'source_uid':row['uid'],
    'annotation_provenance':'Original public ANLI label; not locally reviewed unless included in review sample',
    'token_count':length})
   counts[label]+=1;used.add(key)
   if len(selected)==quota*3:break
  if len(selected)!=quota*3:raise ValueError(f'Insufficient eligible {split} premises: {dict(counts)}')
  return selected,overlength
 training,train_long=sample(train_candidates,1000,'train')
 validation,dev_long=sample(dev_candidates,200,'dev')
 audit=audit_splits({'train':training,'validation':validation})
 assert not ({r['group'] for r in training}&{r['group'] for r in validation})
 OUT.mkdir(parents=True)
 for name,rows in [('train_draft',training),('validation_draft',validation)]:
  (OUT/f'{name}.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf-8')
 reviews=[]
 for split,rows in [('train',training),('validation',validation)]:
  for label in LABEL_MAP.values():
   choices=[r for r in rows if r['nli_label']==label];rng.shuffle(choices)
   for r in choices[:10]:
    reviews.append({**r,'partition':split,'suggested_nli_label':r['nli_label'],
      'human_reviewed':False,'extraction_ok':False,'review_decision':'','notes':''})
 with (OUT/'quality_review.csv').open('w',encoding='utf-8-sig',newline='') as stream:
  writer=csv.DictWriter(stream,fieldnames=list(reviews[0]));writer.writeheader();writer.writerows(reviews)
 manifest={'dataset':'ANLI v1.0','source':'https://github.com/facebookresearch/anli',
  'license':'CC BY-NC 4.0','archive_sha256':sha(ARCHIVE),'seed':42,'audit':audit,
  'training_rounds':dict(Counter(r['source_round'] for r in training)),
  'validation_rounds':dict(Counter(r['source_round'] for r in validation)),
  'quality_review_sample':60,'previous_local_contexts_excluded':len(seen_local),
  'scanned_local_files':scanned,'eligible_training_pool_pairs':len(train_candidates),
  'overlength_candidates_skipped':{'train':train_long,'validation':dev_long},
  'deduplication':'One normalized premise per selected pair; exact normalization only, not semantic/source-article independence.',
  'scope':'Development pilot draft. Training only from official train. Validation only from official R2/R3 dev. No model scores used in selection. No lecture reserved PDFs accessed. Public dataset labels are not all locally confirmed.',
  'file_sha256':{p.name:sha(p) for p in OUT.glob('*.jsonl')}}
 (OUT/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
 (OUT/'README.md').write_text('# Broader ANLI pilot draft\n\n3000 official-training pairs and 600 official-development pairs (R2/R3), balanced by semantic NLI label, one exact normalized premise per pair. Previously used local contexts and all official dev/test contexts are excluded from training. No score-based hard-example selection. Near-duplicate articles and upstream base-model exposure are not ruled out.\n\nReview quality_review.csv: 60 sampled pairs (10 per class per split). Confirm/correct nli_label and mark human_reviewed/extraction_ok TRUE after reading the text. Here extraction_ok means the supplied premise/claim is readable and intact; no PDF involved. Explain changes/exclusions in notes. This is a sample audit, not human confirmation of every dataset label. No training should run before this review is frozen.\n\nSource: https://github.com/facebookresearch/anli ; License: CC BY-NC 4.0. Keep attribution and noncommercial terms. Cached archive reused; no download or training. Reserved Bach/Week14 PDF content remains unopened.\n',encoding='utf-8')
 print(json.dumps({k:v for k,v in manifest.items() if k!='scanned_local_files'},indent=2))


if __name__=='__main__':main()
