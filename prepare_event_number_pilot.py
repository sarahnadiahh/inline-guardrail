"""Prepare a bounded event-attribute learning experiment; no test scoring."""
import json
import argparse
from pathlib import Path

from compare_hard_meaning_pilot import sha
from train_nli import LABELS, audit_splits, read_examples, read_teacher_logits, resolve_focus_indices, text_key

ROOT=Path(__file__).resolve().parent
BASE=ROOT/'training_data/music_lecture_mix_v1'
OUT=ROOT/'training_data/event_number_mix_v1'
SETTINGS=dict(epochs=1,lr=2e-6,batch_size=4,seed=42,last_layers=2,
              maximum_steps=160,eval_every=40,teacher_weight=1,teacher_temperature=2,
              focus_weight=.5,focus_every=2,threshold=.5)


def main():
    global BASE,OUT
    parser=argparse.ArgumentParser()
    parser.add_argument('--broader-numeric',action='store_true')
    args=parser.parse_args()
    if args.broader_numeric:
        BASE=ROOT/'training_data/event_number_mix_v1'
        OUT=ROOT/'training_data/broader_numeric_mix_v1'
    if OUT.exists():raise ValueError('Preserve previous experiment.')
    focus_path=ROOT/('training_data/wanli_numeric_review_v1/reviewed.jsonl' if args.broader_numeric else 'training_data/event_number_training_draft_v1/reviewed.jsonl')
    validation_path=ROOT/'training_data/shinhallyu_number_validation_draft_v1/reviewed.jsonl'
    beethoven_path=ROOT/'training_data/beethoven_validation_context_v2/reviewed.jsonl'
    focus=read_examples(focus_path);validation=read_examples(validation_path)
    if len(focus)!=(90 if args.broader_numeric else 18) or len(validation)!=18:raise ValueError('Unexpected review sizes.')
    if any(r.get('human_reviewed') is not True for r in focus+validation):raise ValueError('Review incomplete.')
    if any(r.get('extraction_ok') is not True for r in validation):raise ValueError('Validation extraction unconfirmed.')
    focus_flag='numeric_relation_relevant' if args.broader_numeric else 'extraction_ok'
    if any(r.get(focus_flag) is not True for r in focus):raise ValueError('Training relevance/extraction unconfirmed.')
    for folder,path in [(focus_path.parent,focus_path),(validation_path.parent,validation_path)]:
        confirmation=json.loads((folder/'review_confirmation.json').read_text(encoding='utf-8'))
        if confirmation['frozen_sha256']!=sha(path):raise ValueError('Reviewed data changed after confirmation.')
    old=read_examples(BASE/'train.jsonl')
    guard=read_examples(BASE/'paraphrase_validation.jsonl')
    if not args.broader_numeric:guard+=read_examples(beethoven_path)
    splits=dict(train=old+focus,validation=validation,paraphrase_validation=guard,test=read_examples(BASE/'test.jsonl'))
    audit=audit_splits(splits)
    resolve_focus_indices(splits['train'],focus)
    for name in ('validation','paraphrase_validation','test'):
        for field in ('filename','source_sha256'):
            a={r[field] for r in splits['train'] if r.get(field)}
            b={r[field] for r in splits[name] if r.get(field)}
            if a&b:raise ValueError(f'Document overlap: {name}/{field}')
    reserved=next(r for r in json.loads((ROOT/'training_data/new_lecture_sources_v1/sources.json').read_text(encoding='utf-8')) if r['proposed_partition']=='reserved_test')
    if any(r.get('source_sha256')==reserved['sha256'] or r.get('filename')==reserved['filename'] for rows in splits.values() for r in rows):raise ValueError('Reserved PDF reused.')
    teacher_path=BASE/'pretrained_teacher_logits.json'
    read_teacher_logits(teacher_path,BASE/'train.jsonl',old)
    teacher=json.loads(teacher_path.read_text(encoding='utf-8'))
    if teacher['teacher_source']!='cross-encoder/nli-deberta-v3-small':raise ValueError('Unexpected teacher.')
    print(f'Loading local teacher to cache {len(focus)} training pairs only...',flush=True)
    import torch
    from transformers import AutoTokenizer,AutoModelForSequenceClassification
    torch.set_num_threads(2)
    tokenizer=AutoTokenizer.from_pretrained(teacher['teacher_source'],local_files_only=True)
    for name,rows in splits.items():
        for row in rows:
            if len(tokenizer(row['context'],row['response'],truncation=False)['input_ids'])>512:raise ValueError(f'Overlength {name}/{row.get("id")}')
    model=AutoModelForSequenceClassification.from_pretrained(teacher['teacher_source'],local_files_only=True).eval()
    ids={str(v).lower():int(k) for k,v in model.config.id2label.items()}
    if set(ids)!=set(LABELS):raise ValueError('Unexpected label order.')
    cached=list(teacher['rows'])
    for start in range(0,len(focus),4):
        batch=focus[start:start+4]
        inputs=tokenizer([r['context'] for r in batch],[r['response'] for r in batch],padding=True,truncation=False,return_tensors='pt')
        with torch.inference_mode():logits=model(**inputs).logits
        for row,vector in zip(batch,logits):cached.append(dict(pair_hashes=[text_key(row['context']),text_key(row['response'])],logits=[float(vector[ids[label]]) for label in LABELS]))
        print(f'Training teacher cache: {min(start+4,len(focus))}/{len(focus)}',flush=True)
    OUT.mkdir(parents=True)
    for name,rows in {**splits,'focus_training':focus}.items():
        (OUT/f'{name}.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf-8')
    (OUT/'pretrained_teacher_logits.json').write_text(json.dumps({**teacher,'rows':cached,'training_sha256':sha(OUT/'train.jsonl'),
        'policy':'Training pairs only. Teacher preservation is masked by agreement with reviewed labels in train_nli.py.'},indent=2),encoding='utf-8')
    read_teacher_logits(OUT/'pretrained_teacher_logits.json',OUT/'train.jsonl',splits['train'])
    settings={**SETTINGS,'maximum_steps':240,'eval_every':60} if args.broader_numeric else SETTINGS
    limits=('90 numeric WANLI training contexts, retaining the earlier 18 event-number claims in ordinary replay. Locally unused contexts are not proof of absence from base-model pretraining.' if args.broader_numeric else 'Small focused pilot; 18 new training claims reuse three passages.')
    manifest=dict(audit=audit,settings=settings,source_checkpoint='training_runs/deberta_hard_meaning_pilot_run1/model',
        selection='Improve Shinhallyu validation macro-F1 while maintaining its source BLOCK recall and losing no source-correct decisions across the 449-case regression guard. No automatic deployment.',
        reviewed_sources={str(p.relative_to(ROOT)):sha(p) for p in [focus_path,validation_path,beethoven_path]},
        limits=limits+' Shinhallyu is document-separated development validation, not an untouched final test. Existing 300-case test JSON is audited only and not scored. Reserved Democratization PDF is not opened.',
        file_sha256={p.name:sha(p) for p in OUT.glob('*.jsonl')})
    (OUT/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print(json.dumps(audit,indent=2),flush=True)


if __name__=='__main__':main()
