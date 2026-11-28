"""Freeze reviewed Ideation validation and add Haptics to training only."""
import csv
import hashlib
import json
from pathlib import Path

from train_nli import LABELS, audit_splits, read_examples, read_teacher_logits, text_key

ROOT = Path(__file__).resolve().parent
BASE = ROOT/'training_data/deberta_voice_mix'
OUT = ROOT/'training_data/lecture_domain_mix_v1'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze_validation():
    source = ROOT/'training_data/ideation_validation_draft/review.csv'
    draft = {r['id']:r for r in read_examples(source.with_name('draft.jsonl'))}
    with source.open(encoding='utf-8-sig',newline='') as f:
        reviews = list(csv.DictReader(f))
    # Spreadsheet exports may append entirely empty rows/columns.
    reviews = [row for row in reviews if any(str(value or '').strip() for value in row.values())]
    for row in reviews:
        if '' in row and not row[''].strip(): del row['']
    if len(reviews)!=len(draft) or {r['id'] for r in reviews}!=set(draft):
        raise ValueError('Review every validation row exactly once')
    approved=[];changes=[]
    for row in reviews:
        if row['human_reviewed'].strip().lower()!='true':raise ValueError(f"Incomplete review: {row['id']}")
        decision=row.get('review_decision','').strip().lower()
        if decision not in ('','keep','change','exclude'):raise ValueError('Unresolved review decision')
        if decision=='exclude':continue
        if row['nli_label'] not in LABELS:raise ValueError('Invalid three-way label')
        if row['filename']!='5. Ideation.pdf' or row['group']!='document-ideation-validation':
            raise ValueError('Keep the whole Ideation document in validation')
        for key in ('context','response','nli_label','page'):
            if str(row[key])!=str(draft[row['id']][key]):changes.append({'id':row['id'],'field':key,'old':draft[row['id']][key],'new':row[key]})
        row['human_reviewed']=True;row['page']=int(row['page']);approved.append(row)
    content=''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in approved)
    target=source.with_name('reviewed.jsonl')
    if target.exists() and target.read_text(encoding='utf-8')!=content:raise ValueError('Preserve previous frozen review')
    target.write_text(content,encoding='utf-8')
    record={'approved':len(approved),'excluded':len(reviews)-len(approved),'changes':changes,
            'review_sha256':digest(source),'frozen_sha256':digest(target),'partition':'validation only',
            'note':'User-confirmed human_reviewed flags; no reviewer identity supplied.'}
    source.with_name('review_confirmation.json').write_text(json.dumps(record,indent=2),encoding='utf-8')
    return read_examples(target)


def main():
    if OUT.exists() and any(OUT.iterdir()):raise ValueError('Preserve the existing prepared experiment')
    validation=freeze_validation()
    added_path=ROOT/'training_data/haptics_training_draft/reviewed.jsonl'
    added=read_examples(added_path)
    if any(r.get('human_reviewed') is not True or r.get('filename')!='7. Haptics.pdf'
           or r['group']!='document-haptics-training' for r in added):raise ValueError('Haptics review/partition invalid')
    original=read_examples(BASE/'train.jsonl')
    splits={'train':original+added,'validation':read_examples(BASE/'validation.jsonl')+validation,
            'paraphrase_validation':read_examples(BASE/'paraphrase_validation.jsonl'),
            'test':read_examples(BASE/'test.jsonl')}
    audit=audit_splits(splits)
    holdout=read_examples(ROOT/'evaluation/tchaikovsky_holdout_v1/reviewed.jsonl')
    held_contexts={text_key(r['context']) for r in holdout}
    if any(text_key(r['context']) in held_contexts for rs in splits.values() for r in rs):
        raise ValueError('Tchaikovsky context leaked into experiment')
    training_filenames={r.get('filename') for r in splits['train'] if r.get('filename')}
    if training_filenames & {r.get('filename') for r in validation+holdout}:raise ValueError('Document leakage')
    cached_path=BASE/'pretrained_teacher_logits.json'
    read_teacher_logits(cached_path,BASE/'train.jsonl',original)
    cached=json.loads(cached_path.read_text(encoding='utf-8'))
    if cached['teacher_source']!='cross-encoder/nli-deberta-v3-small':raise ValueError('Wrong teacher')
    import torch
    from transformers import AutoTokenizer,AutoModelForSequenceClassification
    from tqdm.auto import tqdm
    torch.set_num_threads(2)
    tokenizer=AutoTokenizer.from_pretrained(cached['teacher_source'],local_files_only=True)
    # Validate all pairs before saving; do not silently truncate lecture evidence.
    for name,rs in splits.items():
        for row in rs:
            if len(tokenizer(row['context'],row['response'],truncation=False)['input_ids'])>512:
                raise ValueError(f"Overlength {name} pair {row.get('id','unknown')}")
    model=AutoModelForSequenceClassification.from_pretrained(cached['teacher_source'],local_files_only=True).eval()
    ids={str(v).lower():int(k) for k,v in model.config.id2label.items()}
    if set(ids)!=set(LABELS):raise ValueError('Invalid teacher labels')
    teacher_rows=list(cached['rows'])
    with torch.inference_mode():
        for start in tqdm(range(0,len(added),4),desc='Caching Haptics training predictions',unit='batch'):
            batch=added[start:start+4]
            encoded=tokenizer([r['context'] for r in batch],[r['response'] for r in batch],
                              return_tensors='pt',padding=True,truncation=False)
            logits=model(**encoded).logits[:,[ids[label] for label in LABELS]].tolist()
            teacher_rows.extend({'pair_hashes':[text_key(r['context']),text_key(r['response'])],'logits':values}
                                for r,values in zip(batch,logits))
    OUT.mkdir(parents=True,exist_ok=True)
    for name,rs in splits.items():
        (OUT/f'{name}.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rs),encoding='utf-8')
    # Separate file permits domain-specific validation analysis without mixing partitions.
    (OUT/'ideation_validation.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in validation),encoding='utf-8')
    cache={**cached,'rows':teacher_rows,'training_sha256':digest(OUT/'train.jsonl'),
           'policy':'Only training-pair teacher logits. Existing training cache reused; no Ideation or Tchaikovsky logits cached.'}
    (OUT/'pretrained_teacher_logits.json').write_text(json.dumps(cache,indent=2),encoding='utf-8')
    read_teacher_logits(OUT/'pretrained_teacher_logits.json',OUT/'train.jsonl',splits['train'])
    manifest={'audit':audit,'added_training':len(added),'added_validation':len(validation),
              'document_roles':{'7. Haptics.pdf':'training','5. Ideation.pdf':'validation','Tchaikovsky PDF':'evaluation only; already scored once'},
              'file_hashes':{p.name:digest(p) for p in OUT.glob('*.jsonl')},
              'training_review_sha256':digest(added_path),'source':'cross-encoder/nli-deberta-v3-small',
              'threshold':.5,'seed':42,'epochs':1,'learning_rate':1e-6,
              'limitations':'Only one new training and one new validation deck. Small pilot; no guarantee of beating pretrained. Combined validation may hide domain regressions; inspect Ideation separately before deployment. Tchaikovsky has already been evaluated; repeated results are not a fresh final test.',
              'status':'Prepared, audited, teacher cache extended. No training or deployment.'}
    (OUT/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print(json.dumps(audit,indent=2),flush=True)
    print('Pilot ready. No model trained or deployed.',flush=True)


if __name__=='__main__':main()
