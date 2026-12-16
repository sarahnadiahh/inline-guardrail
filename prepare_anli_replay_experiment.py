"""Freeze sampled ANLI review; assemble public-data pilot with lecture guard."""
import csv
import hashlib
import json
import random
from collections import Counter
from pathlib import Path
from train_nli import read_examples,audit_splits,text_key

ROOT=Path(__file__).resolve().parent
DRAFT=ROOT/'training_data/anli_broader_pilot_draft_20261216'
OUT=ROOT/'training_data/anli_replay_pilot_20261216'


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
 if OUT.exists():raise ValueError('Preserve prepared experiment.')
 manifest=json.loads((DRAFT/'manifest.json').read_text())
 for name,digest in manifest['file_sha256'].items():
  if sha(DRAFT/name)!=digest:raise ValueError('ANLI draft changed.')
 parts={name:read_examples(DRAFT/f'{name}_draft.jsonl') for name in ['train','validation']}
 samples=list(csv.DictReader((DRAFT/'quality_review.csv').open(encoding='utf-8-sig',newline='')))
 if len(samples)!=60 or len({r['id'] for r in samples})!=60:raise ValueError('Review all 60 sample IDs once.')
 lookup={r['id']:(split,r) for split,rows in parts.items() for r in rows}
 reviewed_ids=[];excluded=[];changes=[]
 for row in samples:
  if row['human_reviewed'].strip().lower()!='true':raise ValueError('Sample review incomplete.')
  split,original=lookup[row['id']]
  if row['partition']!=split:raise ValueError('Sample partition changed.')
  for field in ['group','source_dataset','source_round','source_split','source_uid']:
   if row[field]!=str(original[field]):raise ValueError('Sample provenance changed.')
  decision=row['review_decision'].strip().lower()
  if decision not in ('','keep','change','exclude'):raise ValueError('Unknown review decision.')
  edits={k:{'before':original[k],'after':row[k]} for k in ['context','response','nli_label'] if original[k]!=row[k]}
  if edits and (decision!='change' or not row['notes'].strip()):raise ValueError('Explain review changes.')
  if decision=='exclude':
   if not row['notes'].strip():raise ValueError('Explain exclusions.')
   excluded.append(row['id']);continue
  if row['extraction_ok'].strip().lower()!='true':raise ValueError('Sample text unconfirmed.')
  if row['nli_label'] not in ('entailment','contradiction','neutral'):raise ValueError('Invalid label.')
  original.update({k:row[k] for k in ['context','response','nli_label']})
  original.update(human_reviewed=True,extraction_ok=True,review_notes=row['notes'])
  reviewed_ids.append(row['id'])
  if edits:changes.append({'id':row['id'],'edits':edits})
 parts={split:[r for r in rows if r['id'] not in excluded] for split,rows in parts.items()}
 # Smaller ordinary replay prevents replacing general NLI entirely with ANLI.
 general=read_examples(ROOT/'training_data/deberta_voice_mix/train.jsonl')
 rng=random.Random(42);replay=[]
 for label in ['contradiction','entailment','neutral']:
  pool=[r for r in general if r.get('source')=='WANLI' and r['nli_label']==label]
  replay+=rng.sample(pool,200)
 lectures=read_examples(ROOT/'training_data/numeric_temporal_pilot_20261216/train.jsonl')
 domain=[r for r in lectures if r.get('partition')=='train' and r.get('source_sha256')]
 assert len(domain)==143
 lecture_validation=read_examples(ROOT/'training_data/expanded_lecture_pilot_20261216/validation.jsonl')
 prior_guard=read_examples(ROOT/'training_data/deberta_voice_mix/paraphrase_validation.jsonl')
 # Combined regression guard includes lecture validation, but is not training.
 splits={'train':parts['train']+replay+domain,'validation':parts['validation'],
         'paraphrase_validation':prior_guard+lecture_validation,
         'test':read_examples(ROOT/'training_data/deberta_voice_mix/test.jsonl')}
 audit=audit_splits(splits)
 from transformers import AutoTokenizer
 tokenizer=AutoTokenizer.from_pretrained('cross-encoder/nli-deberta-v3-small',local_files_only=True)
 maximum=0
 for split,rows in splits.items():
  for r in rows:
   length=len(tokenizer(r['context'],r['response'],truncation=False)['input_ids'])
   if length>512:raise ValueError(f'Overlength {split}/{r.get("id")}')
   maximum=max(maximum,length)
 OUT.mkdir(parents=True)
 for name,rows in splits.items():
  (OUT/f'{name}.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf-8')
 confirmation={'reviewed_sample_count':len(reviewed_ids),'sample_ids':reviewed_ids,'excluded':excluded,'changes':changes,
  'review_sha256':sha(DRAFT/'quality_review.csv'),'note':'Only the stratified sample was locally reviewed. Other ANLI examples retain original public labels.'}
 (DRAFT/'review_confirmation.json').write_text(json.dumps(confirmation,indent=2),encoding='utf-8')
 record={'audit':audit,'review':confirmation,'composition':{'anli':len(parts['train']),'wanli_replay':len(replay),'reviewed_lecture':len(domain)},
  'guard_ranges':{'previous_regression':[0,len(prior_guard)],'lecture_validation':[len(prior_guard),len(prior_guard)+len(lecture_validation)]},
  'maximum_pair_tokens':maximum,'source':'cross-encoder/nli-deberta-v3-small',
  'settings':{'epochs':1,'max_steps':240,'lr':1e-6,'batch_size':4,'seed':42,'train_last_layers':6,'eval_every_steps':80,'threshold':.5},
  'selection':'Improve ANLI development macro-F1 over pretrained on the same 600 pairs, maintain its BLOCK recall, and lose no pretrained-correct decisions in the combined 66-case guard.',
  'scope':'Training-only intervention changes public data composition. Primary validation is now ANLI development, so its accuracy is not comparable to the prior 80% lecture accuracy. Report lecture scores separately. One normalized premise is not guaranteed one independent source article. No reserved lecture PDF access or final-test scoring. No automatic deployment.',
  'file_sha256':{p.name:sha(p) for p in OUT.glob('*.jsonl')}}
 (OUT/'manifest.json').write_text(json.dumps(record,indent=2),encoding='utf-8')
 print(json.dumps({k:v for k,v in record.items() if k!='review'},indent=2))


if __name__=='__main__':main()
