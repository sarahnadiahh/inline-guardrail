"""Prepare one guarded, partial-layer pilot without touching reserved diagnostics."""
import csv
import hashlib
import json
from pathlib import Path

from train_nli import LABELS,audit_splits,read_examples,read_teacher_logits,text_key

ROOT=Path(__file__).resolve().parent
BASE=ROOT/'training_data/lecture_domain_mix_v1'
OUT=ROOT/'training_data/source_identity_mix_v1'


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze_validation():
    folder=ROOT/'training_data/source_identity_validation_draft'
    draft={r['id']:r for r in read_examples(folder/'draft.jsonl')}
    with (folder/'review.csv').open(encoding='utf-8-sig',newline='') as f:
        reviews=[r for r in csv.DictReader(f) if r.get('id','').strip()]
    if len(reviews)!=18 or len({r['id'] for r in reviews})!=18 or {r['id'] for r in reviews}!=set(draft):
        raise ValueError('Expected all 18 validation reviews exactly once')
    approved=[];changes=[]
    for row in reviews:
        if row['human_reviewed'].strip().lower()!='true':raise ValueError('Review incomplete')
        decision=row.get('review_decision','').strip().lower()
        if decision not in ('','keep','change','exclude'):raise ValueError('Put explanatory comments in notes')
        if decision=='exclude':continue
        if row['nli_label'] not in LABELS:raise ValueError('Invalid NLI label')
        for key in ('context','response','nli_label','group'):
            if row[key]!=draft[row['id']][key]:changes.append({'id':row['id'],'field':key,'old':draft[row['id']][key],'new':row[key]})
        approved.append({k:(True if k=='human_reviewed' else v) for k,v in row.items() if k})
    content=''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in approved)
    path=folder/'reviewed.jsonl'
    if path.exists() and path.read_text(encoding='utf-8')!=content:raise ValueError('Preserve frozen validation data')
    path.write_text(content,encoding='utf-8')
    (folder/'review_confirmation.json').write_text(json.dumps({'approved':len(approved),'excluded':len(reviews)-len(approved),
        'changes':changes,'review_sha256':sha(folder/'review.csv'),'frozen_sha256':sha(path),
        'role':'Validation guard only, not training. User-confirmed review flags.'},indent=2),encoding='utf-8')
    return approved


def main():
    if OUT.exists() and any(OUT.iterdir()):raise ValueError('Preserve the existing experiment mixture')
    domain_validation=freeze_validation()
    added_path=ROOT/'training_data/source_identity_training_draft/reviewed.jsonl'
    added=read_examples(added_path)
    if any(r.get('human_reviewed') is not True for r in added):raise ValueError('Training review incomplete')
    original=read_examples(BASE/'train.jsonl')
    splits={'train':original+added,'validation':read_examples(BASE/'validation.jsonl'),
            'test':read_examples(BASE/'test.jsonl'),
            'paraphrase_validation':read_examples(BASE/'paraphrase_validation.jsonl')+domain_validation}
    reserved=read_examples(ROOT/'evaluation/meaning_controls_v1/reviewed.jsonl')
    audit=audit_splits({**splits,'reserved_meaning_diagnostics':reserved})
    teacher_path=BASE/'pretrained_teacher_logits.json'
    read_teacher_logits(teacher_path,BASE/'train.jsonl',original)
    teacher=json.loads(teacher_path.read_text(encoding='utf-8'))
    if teacher['teacher_source']!='cross-encoder/nli-deberta-v3-small':raise ValueError('Unexpected teacher')
    import torch
    from tqdm.auto import tqdm
    from transformers import AutoTokenizer,AutoModelForSequenceClassification
    torch.set_num_threads(2)
    tokenizer=AutoTokenizer.from_pretrained(teacher['teacher_source'],local_files_only=True)
    for name,rows in splits.items():
        for row in rows:
            if len(tokenizer(row['context'],row['response'],truncation=False)['input_ids'])>512:
                raise ValueError(f'Overlength input in {name}')
    model=AutoModelForSequenceClassification.from_pretrained(teacher['teacher_source'],local_files_only=True).eval()
    indices={v.lower():int(k) for k,v in model.config.id2label.items()}
    if set(indices)!=set(LABELS):raise ValueError('Invalid teacher class mapping')
    cached=list(teacher['rows'])
    with torch.inference_mode():
        for start in tqdm(range(0,len(added),4),desc='Caching new training-only teacher scores',unit='batch'):
            batch=added[start:start+4]
            encoded=tokenizer([r['context'] for r in batch],[r['response'] for r in batch],padding=True,truncation=False,return_tensors='pt')
            logits=model(**encoded).logits[:,[indices[label] for label in LABELS]].tolist()
            cached.extend({'pair_hashes':[text_key(r['context']),text_key(r['response'])],'logits':values}
                          for r,values in zip(batch,logits))
    OUT.mkdir(parents=True,exist_ok=True)
    for name,rows in splits.items():
        (OUT/f'{name}.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf-8')
    (OUT/'identity_validation.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in domain_validation),encoding='utf-8')
    (OUT/'pretrained_teacher_logits.json').write_text(json.dumps({**teacher,'training_sha256':sha(OUT/'train.jsonl'),'rows':cached,
        'policy':'Teacher scores only on training pairs. No new validation/guard or reserved diagnostic targets cached for training.'},indent=2),encoding='utf-8')
    read_teacher_logits(OUT/'pretrained_teacher_logits.json',OUT/'train.jsonl',splits['train'])
    manifest={'audit':audit,'new_training_pairs':len(added),'new_validation_guard_pairs':len(domain_validation),
        'source_checkpoint':'training_runs/deberta_lecture_domain_run1/model','training_scope':'last two encoder layers plus NLI head/pooler; frozen backbone dropout disabled',
        'planned_settings':{'epochs':1,'lr':1e-6,'seed':42,'batch_size':4,'threshold':.5,'teacher_weight':1,'teacher_temperature':2},
        'selection':'Improved main validation macro-F1, no lower BLOCK recall, no lost baseline-correct decisions in combined paraphrase/identity guard.',
        'limitations':'Small synthetic pilot. Targeted examples and layer freezing change together, so any change cannot be attributed to one factor. No oversampling. Training uses existing text representation; normalization sensitivity remains a separate deployment issue. Reserved diagnostics are known development data, not an independent final test.',
        'file_sha256':{p.name:sha(p) for p in OUT.glob('*.jsonl')},
        'status':'Prepared and audited only; existing checkpoints/demo unchanged.'}
    (OUT/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print(json.dumps(audit,indent=2),flush=True)
    print('Pilot prepared; no training started.',flush=True)


if __name__=='__main__':main()
