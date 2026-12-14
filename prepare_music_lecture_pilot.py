"""Prepare one document-separated lecture pilot without starting training."""
import json
from pathlib import Path

from compare_hard_meaning_pilot import sha
from train_nli import LABELS, audit_splits, read_examples, read_teacher_logits, text_key

ROOT=Path(__file__).resolve().parent
BASE=ROOT/'training_data/hard_meaning_mix_v1'
OUT=ROOT/'training_data/music_lecture_mix_v1'


def main():
    if OUT.exists(): raise ValueError('Preserve the existing prepared experiment.')
    added_path=ROOT/'training_data/music_lecture_training_draft_v1/reviewed.jsonl'
    validation_path=ROOT/'training_data/beethoven_validation_draft_v1/reviewed.jsonl'
    added=read_examples(added_path); validation=read_examples(validation_path)
    if len(added)!=36 or len(validation)!=24: raise ValueError('Unexpected reviewed set sizes.')
    if any(r.get('human_reviewed') is not True for r in added+validation): raise ValueError('Review incomplete.')
    if any(r.get('extraction_ok') is not True for r in validation): raise ValueError('Extraction review incomplete.')
    original=read_examples(BASE/'train.jsonl')
    regression=read_examples(BASE/'validation.jsonl')+read_examples(BASE/'paraphrase_validation.jsonl')
    splits=dict(train=original+added,validation=validation,paraphrase_validation=regression,
                test=read_examples(BASE/'test.jsonl'))
    audit=audit_splits(splits)
    for name in ('validation','paraphrase_validation','test'):
        if {r.get('filename') for r in splits['train'] if r.get('filename')} & {r.get('filename') for r in splits[name] if r.get('filename')}:
            raise ValueError('Training/evaluation document overlap.')
    cache_path=BASE/'pretrained_teacher_logits.json'
    read_teacher_logits(cache_path,BASE/'train.jsonl',original)
    cache=json.loads(cache_path.read_text(encoding='utf-8'))
    source='cross-encoder/nli-deberta-v3-small'
    if cache['teacher_source']!=source: raise ValueError('Unexpected teacher source.')
    print('Loading local tokenizer and pretrained teacher for 36 training pairs only...',flush=True)
    import torch
    from transformers import AutoTokenizer,AutoModelForSequenceClassification
    torch.set_num_threads(2)
    tokenizer=AutoTokenizer.from_pretrained(source,local_files_only=True)
    for name,rows in splits.items():
        for row in rows:
            if len(tokenizer(row['context'],row['response'],truncation=False)['input_ids'])>512:
                raise ValueError(f'Overlength input: {name}/{row.get("id")}')
    model=AutoModelForSequenceClassification.from_pretrained(source,local_files_only=True).eval()
    ids={str(v).lower():int(k) for k,v in model.config.id2label.items()}
    if set(ids)!=set(LABELS): raise ValueError('Unexpected teacher labels.')
    cached=list(cache['rows'])
    for start in range(0,len(added),4):
        batch=added[start:start+4]
        inputs=tokenizer([r['context'] for r in batch],[r['response'] for r in batch],padding=True,truncation=False,return_tensors='pt')
        with torch.inference_mode(): logits=model(**inputs).logits
        for row,vector in zip(batch,logits):
            cached.append(dict(pair_hashes=[text_key(row['context']),text_key(row['response'])],
                               logits=[float(vector[ids[label]]) for label in LABELS]))
        print(f'Training-only teacher cache: {min(start+4,len(added))}/{len(added)}',flush=True)
    OUT.mkdir(parents=True)
    for name,rows in splits.items():
        (OUT/f'{name}.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf-8')
    teacher={**cache,'rows':cached,'training_sha256':sha(OUT/'train.jsonl'),
             'policy':'Training pairs only; no new validation or reserved-test teacher targets.'}
    (OUT/'pretrained_teacher_logits.json').write_text(json.dumps(teacher,indent=2),encoding='utf-8')
    read_teacher_logits(OUT/'pretrained_teacher_logits.json',OUT/'train.jsonl',splits['train'])
    manifest=dict(audit=audit,source_checkpoint='training_runs/deberta_hard_meaning_pilot_run1/model',
        new_training_pairs=36,primary_validation='Beethoven: 24 cases, one separate document',
        regression_guard='371 existing development cases plus 54 existing paraphrase controls; no loss of source-correct binary decisions allowed',
        selection='Strictly improve Beethoven macro-F1, maintain its source BLOCK recall, and pass the regression guard. Threshold remains 0.5.',
        settings=dict(epochs=1,lr=1e-6,batch_size=4,last_layers=2,seed=42,teacher_weight=1,teacher_temperature=2),
        limitations='Only 8 supported validation cases. A gain of one case is not proof of broad superiority. New training coverage and validation selection change together. No automatic activation. Existing test JSON is audited for overlap but is not scored; Democratization PDF is not opened.',
        reviewed_source_sha256=dict(training=sha(added_path),validation=sha(validation_path)),
        file_sha256={p.name:sha(p) for p in OUT.glob('*.jsonl')})
    (OUT/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print(json.dumps(audit,indent=2),flush=True)
    print('Prepared only; no training started.',flush=True)


if __name__=='__main__': main()
