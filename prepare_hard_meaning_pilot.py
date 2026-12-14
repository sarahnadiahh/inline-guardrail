"""Prepare a fixed focused-training pilot; never run optimization or deploy."""
import csv
import hashlib
import json
import math
from pathlib import Path
from train_nli import LABELS,read_examples,audit_splits,read_teacher_logits,text_key,resolve_focus_indices

ROOT=Path(__file__).resolve().parent
BASE=ROOT/'training_data/lecture_domain_mix_v1'
OUT=ROOT/'training_data/hard_meaning_mix_v1'


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze_validation():
    folder=ROOT/'training_data/hard_meaning_validation_draft_v1'
    draft={r['id']:r for r in read_examples(folder/'draft.jsonl')}
    with (folder/'review.csv').open(encoding='utf-8-sig',newline='') as stream:rows=list(csv.DictReader(stream))
    if len(rows)!=12 or len({r['id'] for r in rows})!=12 or {r['id'] for r in rows}!=set(draft):
        raise ValueError('Expected all twelve validation cases once.')
    approved=[];changes=[];excluded=[]
    for row in rows:
        if row['human_reviewed'].strip().lower()!='true':raise ValueError('Validation review incomplete')
        decision=row['review_decision'].strip().lower()
        if decision not in ('','keep','change','exclude'):raise ValueError('Put explanatory comments in notes')
        if decision=='exclude':excluded.append(row['id']);continue
        if row['nli_label'] not in LABELS:raise ValueError('Invalid reviewed label')
        for field in ('context','response','group','nli_label'):
            if row[field]!=draft[row['id']][field]:changes.append({'id':row['id'],'field':field,'old':draft[row['id']][field],'new':row[field]})
        approved.append({**row,'human_reviewed':True})
    content=''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in approved)
    path=folder/'reviewed.jsonl'
    if path.exists() and path.read_text(encoding='utf-8')!=content:raise ValueError('Preserve frozen validation data')
    path.write_text(content,encoding='utf-8')
    (folder/'review_confirmation.json').write_text(json.dumps({'approved':len(approved),'excluded':excluded,
        'changes':changes,'review_sha256':sha(folder/'review.csv'),'frozen_sha256':sha(path),
        'role':'Validation-only; never used as training targets.'},indent=2),encoding='utf-8')
    return approved


def main():
    if OUT.exists():raise ValueError('Preserve the prepared experiment; use a new version.')
    new_validation=freeze_validation()
    focused=read_examples(ROOT/'training_data/hard_meaning_training_draft_v1/reviewed.jsonl')
    if not all(r.get('human_reviewed') is True for r in focused):raise ValueError('Training review incomplete')
    original=read_examples(BASE/'train.jsonl')
    splits={'train':original+focused,'validation':read_examples(BASE/'validation.jsonl')+new_validation,
        'paraphrase_validation':read_examples(ROOT/'training_data/source_identity_mix_v1/paraphrase_validation.jsonl'),
        'test':read_examples(BASE/'test.jsonl')}
    reserved=read_examples(ROOT/'evaluation/meaning_controls_v1/reviewed.jsonl')
    audit=audit_splits({**splits,'known_reserved_diagnostics':reserved})
    focus_indices=resolve_focus_indices(splits['train'],focused)
    with (ROOT/'heldout_test.jsonl').open(encoding='utf-8') as stream:
        heldout_contexts={text_key(json.loads(s)['evidence']) for s in stream if s.strip()}
    if any(text_key(r['context']) in heldout_contexts for r in focused+new_validation):
        raise ValueError('Known comparison context reused.')
    teacher_path=BASE/'pretrained_teacher_logits.json'
    read_teacher_logits(teacher_path,BASE/'train.jsonl',original)
    teacher=json.loads(teacher_path.read_text(encoding='utf-8'))
    if teacher['teacher_source']!='cross-encoder/nli-deberta-v3-small':raise ValueError('Unexpected teacher')
    screen=json.loads((ROOT/'training_runs/hard_meaning_training_screen_v1/report.json').read_text(encoding='utf-8'))
    if screen['source']!=teacher['teacher_source']:raise ValueError('Screening source differs from teacher')
    screened={r['id']:r for r in screen['results']}
    cached=list(teacher['rows'])
    for row in focused:
        source=screened[row['id']]
        if any(text_key(row[k])!=text_key(source[k]) for k in ('context','response')):
            raise ValueError('Reviewed pair changed; refresh training-only teacher scores.')
        probabilities=[source['nli_scores'][label] for label in LABELS]
        if not all(math.isfinite(p) and p>0 for p in probabilities) or abs(sum(probabilities)-1)>.00001:
            raise ValueError('Teacher probabilities invalid')
        # log softmax differs from the original logits only by a common constant.
        # Its softmax at any temperature is therefore equivalent for teacher KL.
        cached.append({'pair_hashes':[text_key(row['context']),text_key(row['response'])],
                       'logits':[math.log(p) for p in probabilities]})
    from transformers import AutoTokenizer
    tokenizer=AutoTokenizer.from_pretrained(teacher['teacher_source'],local_files_only=True)
    for name,rows in splits.items():
        for row in rows:
            if len(tokenizer(row['context'],row['response'],truncation=False)['input_ids'])>512:
                raise ValueError(f'Overlength pair in {name}')
    OUT.mkdir()
    for name,rows in {**splits,'focus_training':focused,'target_validation':new_validation}.items():
        (OUT/f'{name}.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf-8')
    cache={**teacher,'training_sha256':sha(OUT/'train.jsonl'),'rows':cached,
        'new_rows_representation':'Log probabilities from the saved training-only pretrained screen; equivalent to logits up to an additive constant.',
        'policy':'Teacher targets only for training pairs; no validation, guard or test targets.'}
    (OUT/'pretrained_teacher_logits.json').write_text(json.dumps(cache,indent=2),encoding='utf-8')
    read_teacher_logits(OUT/'pretrained_teacher_logits.json',OUT/'train.jsonl',splits['train'])
    manifest={'audit':audit,'focused_training_pairs':len(focus_indices),'new_validation_pairs':len(new_validation),
        'source_checkpoint':'training_runs/deberta_lecture_domain_run1/model',
        'settings':{'epochs':1,'lr':1e-6,'batch_size':4,'seed':42,'last_layers':2,
                    'teacher_weight':1,'teacher_temperature':2,'focus_weight':.5,'focus_every':4,'threshold':.5},
        'selection':'Improve combined 371-case validation macro-F1, maintain source validation BLOCK recall, and lose no baseline-correct decisions in the existing 54-case guard. No test scoring or automatic deployment.',
        'limitations':'Small reviewed synthetic pilot with extra exposure to new training examples. Added data and focused practice change together; any gain cannot be attributed to only one. New 12-case validation shares error categories but not contexts with training. Existing 40-case diagnostics are not used for checkpoint selection and are no longer an untouched final test.',
        'file_sha256':{p.name:sha(p) for p in OUT.glob('*.jsonl')}}
    (OUT/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print(json.dumps(audit,indent=2),flush=True)
    print('Pilot prepared; no training started.',flush=True)


if __name__=='__main__':main()
