"""Freeze reviewed same-claim contrasts and prepare a bounded pilot."""
import csv
import hashlib
import json
import math
from pathlib import Path
from train_nli import LABELS,read_examples,audit_splits,read_teacher_logits,text_key,resolve_context_contrasts

ROOT=Path(__file__).resolve().parent
BASE=ROOT/'training_data/hard_meaning_mix_v1'
DRAFT=ROOT/'training_data/context_contrast_training_draft_v1'
OUT=ROOT/'training_data/context_contrast_mix_v1'


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    if OUT.exists():raise ValueError('Preserve the prepared pilot; use a new version.')
    original_draft={r['id']:r for r in read_examples(DRAFT/'draft.jsonl')}
    with (DRAFT/'review.csv').open(encoding='utf-8-sig',newline='') as stream:reviews=list(csv.DictReader(stream))
    if len(reviews)!=24 or len({r['id'] for r in reviews})!=24 or {r['id'] for r in reviews}!=set(original_draft):
        raise ValueError('Expected all 24 contrast reviews once.')
    approved=[];changes=[];excluded=[]
    for row in reviews:
        if row['human_reviewed'].strip().lower()!='true':raise ValueError('Review incomplete')
        decision=row['review_decision'].strip().lower()
        if decision not in ('','keep','change','exclude'):raise ValueError('Put explanatory comments in notes')
        if decision=='exclude':excluded.append(row['id']);continue
        if row['nli_label'] not in LABELS:raise ValueError('Invalid reviewed label')
        for key in ('context','response','group','nli_label'):
            if row[key]!=original_draft[row['id']][key]:changes.append({'id':row['id'],'field':key,'old':original_draft[row['id']][key],'new':row[key]})
        approved.append({**row,'human_reviewed':True,'purpose':'reviewed training-only contrast; not yet trained'})
    resolve_context_contrasts(approved,approved)
    content=''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in approved)
    frozen=DRAFT/'reviewed.jsonl'
    if frozen.exists() and frozen.read_text(encoding='utf-8')!=content:raise ValueError('Preserve frozen review.')
    frozen.write_text(content,encoding='utf-8')
    (DRAFT/'review_confirmation.json').write_text(json.dumps({'approved':len(approved),'changes':changes,'excluded':excluded,
        'review_sha256':sha(DRAFT/'review.csv'),'frozen_sha256':sha(frozen),
        'note':'User-confirmed review flags; independent reviewer identity not recorded.'},indent=2),encoding='utf-8')
    old=read_examples(BASE/'train.jsonl')
    splits={'train':old+approved,'validation':read_examples(BASE/'validation.jsonl'),
        'paraphrase_validation':read_examples(BASE/'paraphrase_validation.jsonl'),
        'test':read_examples(BASE/'test.jsonl')}
    audit=audit_splits({**splits,'known_reserved_diagnostics':read_examples(ROOT/'evaluation/meaning_controls_v1/reviewed.jsonl')})
    groups=resolve_context_contrasts(splits['train'],approved)
    teacher_path=BASE/'pretrained_teacher_logits.json'
    read_teacher_logits(teacher_path,BASE/'train.jsonl',old)
    teacher=json.loads(teacher_path.read_text(encoding='utf-8'))
    screen=json.loads((ROOT/'training_runs/context_contrast_training_screen_v1/report.json').read_text(encoding='utf-8'))
    if teacher['teacher_source']!=screen['source']:raise ValueError('Teacher source mismatch')
    scored={r['id']:r for r in screen['results']};cached=list(teacher['rows'])
    for row in approved:
        item=scored[row['id']]
        if any(text_key(row[k])!=text_key(item[k]) for k in ('context','response')):
            raise ValueError('Pair changed in review; refresh training-only teacher scores.')
        probabilities=[item['nli_scores'][label] for label in LABELS]
        if not all(math.isfinite(p) and p>0 for p in probabilities) or abs(sum(probabilities)-1)>.00001:
            raise ValueError('Invalid teacher probabilities')
        cached.append({'pair_hashes':[text_key(row['context']),text_key(row['response'])],
            'logits':[math.log(p) for p in probabilities]})
    from transformers import AutoTokenizer
    tokenizer=AutoTokenizer.from_pretrained(teacher['teacher_source'],local_files_only=True)
    for name,rows in splits.items():
        for row in rows:
            if len(tokenizer(row['context'],row['response'],truncation=False)['input_ids'])>512:
                raise ValueError(f'Overlength pair in {name}')
    OUT.mkdir()
    for name,rows in {**splits,'context_contrasts':approved}.items():
        (OUT/f'{name}.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf-8')
    (OUT/'pretrained_teacher_logits.json').write_text(json.dumps({**teacher,'training_sha256':sha(OUT/'train.jsonl'),'rows':cached,
        'policy':'General-replay teacher targets on training rows only. New rows use log probabilities, equivalent to logits up to an additive constant. Validation/guard/test excluded.'}),encoding='utf-8')
    read_teacher_logits(OUT/'pretrained_teacher_logits.json',OUT/'train.jsonl',splits['train'])
    (OUT/'manifest.json').write_text(json.dumps({'audit':audit,'contrast_groups':len(groups),
        'source_checkpoint':'training_runs/deberta_hard_meaning_pilot_run1/model',
        'planned_settings':{'epochs':1,'max_steps_per_epoch':120,'lr':2e-6,'batch_size':4,'seed':42,
            'last_layers':2,'teacher_weight':1,'teacher_temperature':2,
            'contrast_weight':.5,'contrast_margin':.2,'contrast_every':1,'threshold':.5,'evaluate_every_steps':24},
        'selection':'Strictly improve 371-case development validation macro-F1, maintain source BLOCK recall, and lose no source-correct 54-case guard decisions. No test scoring or deployment.',
        'limitations':'Short exploratory pilot: new same-claim contrasts, extra grouped supervision and learning-rate schedule differ from previous run. General replay is a seeded subset because updates are capped. Existing validation is development data; future generalization claims need untouched evidence. No automatic model replacement.',
        'hashes':{p.name:sha(p) for p in OUT.glob('*.jsonl')}},indent=2),encoding='utf-8')
    print(json.dumps(audit,indent=2),flush=True)
    print(f'Prepared {len(groups)} complete contrast groups. No training started.',flush=True)


if __name__=='__main__':main()
