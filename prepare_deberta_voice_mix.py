"""Merge reviewed voice templates; extend training-only teacher cache offline."""
import csv
import hashlib
import json
from pathlib import Path

import torch
from tqdm.auto import tqdm
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from train_nli import LABELS, audit_splits, read_examples, read_teacher_logits, text_key

ROOT=Path(__file__).resolve().parent


def main():
    draft=ROOT/'training_data/deberta_voice_training_draft'
    source=ROOT/'training_data/deberta_paraphrase_mix_v2'
    out=ROOT/'training_data/deberta_voice_mix'
    if out.exists() and any(out.iterdir()):
        raise ValueError('Preserve the existing prepared mixture')
    added=read_examples(draft/'additional_train_draft.jsonl')
    representatives={}
    for row in added:representatives.setdefault(row['template_key'],row)
    with (draft/'template_review.csv').open(encoding='utf-8-sig',newline='') as f:
        reviews=list(csv.DictReader(f))
    if len(reviews)!=36 or {r['template_key'] for r in reviews}!=set(representatives):
        raise ValueError('Review every template exactly once')
    labels={}
    for review in reviews:
        old=representatives[review['template_key']]
        if review['human_reviewed'].strip().lower()!='true':raise ValueError('Template review incomplete')
        if (review['context'],review['response'])!=(old['context'],old['response']):
            raise ValueError('Edited template text requires regenerated examples')
        label=review['nli_label'].strip().lower()
        if label not in LABELS:raise ValueError('Invalid reviewed label')
        labels[review['template_key']]=label
    for row in added:
        row['nli_label']=labels[row['template_key']]
        row['template_reviewed']=True
        # Representative template review is not individual review of substitutions.
        row['human_reviewed']=False
    original=read_examples(source/'train.jsonl')
    teacher_path=source/'pretrained_teacher_logits.json'
    read_teacher_logits(teacher_path,source/'train.jsonl',original)
    cached=json.loads(teacher_path.read_text(encoding='utf-8'))
    assert cached['teacher_source']=='cross-encoder/nli-deberta-v3-small'
    splits={'train':original+added,'validation':read_examples(source/'validation.jsonl'),
            'test':read_examples(source/'test.jsonl'),
            'paraphrase_validation':read_examples(source/'expanded_paraphrase_validation.jsonl')}
    audit=audit_splits(splits)
    held={text_key(r[k]) for split in ('validation','test','paraphrase_validation')
          for r in splits[split] for k in ('context','response')}
    assert not held & {text_key(r[k]) for r in added for k in ('context','response')}
    torch.set_num_threads(2)
    tokenizer=AutoTokenizer.from_pretrained(cached['teacher_source'],local_files_only=True)
    model=AutoModelForSequenceClassification.from_pretrained(cached['teacher_source'],local_files_only=True).eval()
    indices={str(v).lower():int(k) for k,v in model.config.id2label.items()}
    assert set(indices)==set(LABELS)
    teacher_rows=list(cached['rows'])
    with torch.inference_mode():
        for start in tqdm(range(0,len(added),4),desc='Caching new training pairs',unit='batch',mininterval=1):
            rows=added[start:start+4]
            inputs=tokenizer([r['context'] for r in rows],[r['response'] for r in rows],
                             truncation=False,padding=True,return_tensors='pt')
            assert inputs['input_ids'].shape[1]<=512
            logits=model(**inputs).logits[:,[indices[label] for label in LABELS]].tolist()
            teacher_rows += [{'pair_hashes':[text_key(r['context']),text_key(r['response'])],'logits':values}
                             for r,values in zip(rows,logits)]
    out.mkdir(parents=True,exist_ok=True)
    train_path=out/'train.jsonl'
    train_path.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in splits['train']),encoding='utf-8')
    for name,filename in [('validation','validation'),('test','test'),
                          ('paraphrase_validation','expanded_paraphrase_validation')]:
        (out/f'{name}.jsonl').write_bytes((source/f'{filename}.jsonl').read_bytes())
    teacher={**cached,'training_sha256':hashlib.sha256(train_path.read_bytes()).hexdigest(),'rows':teacher_rows}
    (out/'pretrained_teacher_logits.json').write_text(json.dumps(teacher,indent=2),encoding='utf-8')
    read_teacher_logits(out/'pretrained_teacher_logits.json',train_path,read_examples(train_path))
    manifest={'audit':audit,'added_voice_examples':len(added),'reviewed_templates':len(reviews),
              'review_sha256':hashlib.sha256((draft/'template_review.csv').read_bytes()).hexdigest(),
              'teacher_cache_policy':'Reuse unchanged original training predictions; append pretrained scores only for new training pairs. No validation/test/guard targets are distilled.',
              'limitations':'Synthetic templates reviewed through 36 representatives, not every substitution. Guard contains known development cases, not an independent benchmark.',
              'status':'Prepared; no training or deployment. All prior files preserved.'}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print(f'Prepared {len(splits["train"])} training pairs; retained 323 general and 36 paraphrase validation pairs. No training started.',flush=True)


if __name__=='__main__':
    main()
