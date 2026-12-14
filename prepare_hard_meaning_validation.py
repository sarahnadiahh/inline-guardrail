"""Freeze reviewed training candidates and prepare context-separated validation."""
import csv
import hashlib
import json
from pathlib import Path
from train_nli import read_examples, audit_splits, text_key

ROOT=Path(__file__).resolve().parent
TRAIN=ROOT/'training_data/hard_meaning_training_draft_v1'
OUT=ROOT/'training_data/hard_meaning_validation_draft_v1'
GROUPS=[
 ('causal_relation',
  'The quarry access road was closed because heavy rain made the slope unstable. The road closure was a response to the instability, not its cause.',
  [('entailment','Rain-related slope instability caused the quarry access road to close.'),
   ('contradiction','Closing the quarry access road caused the slope to become unstable.'),
   ('neutral','The access road reopened three days after the heavy rain.')]),
 ('list_scope',
  'Building inspection modes\nNo occupants present:\n- Fire-door inspection\n- Ventilation measurement\nOccupants present:\n- Guided evacuation rehearsal',
  [('entailment','Fire-door inspection and ventilation measurement are listed under the mode with no occupants present.'),
   ('contradiction','Fire-door inspection is listed under the mode with occupants present.'),
   ('neutral','Ventilation measurement takes twice as long as a fire-door inspection.')]),
 ('quantified_paraphrase',
  'Archive quality review\nRecommended review group:\n- 5\u20137 inspectors can usually identify about 80% of cataloguing errors.\n- Finding every error is not guaranteed.',
  [('entailment','Five to seven inspectors can typically find approximately eighty percent of the cataloguing errors.'),
   ('contradiction','Five to seven inspectors are guaranteed to identify every cataloguing error.'),
   ('neutral','Every cataloguing error missed by the inspectors concerns an incorrect publication date.')]),
 ('real_source_unspecified_identity',
  'An audio drama about a coastal factory uses genuine workers\' oral histories as source material. Its narrator describes recurring work routines, but the production notes do not establish the narrator\'s identity.',
  [('entailment','Genuine oral histories from workers supplied material for the coastal-factory audio drama.'),
   ('contradiction','The coastal-factory audio drama was created without using genuine workers\' oral histories.'),
   ('neutral','The narrator is one particular real worker who contributed an oral history.')]),
]


def main():
    if OUT.exists():raise ValueError('Preserve existing validation review.')
    draft={r['id']:r for r in read_examples(TRAIN/'draft.jsonl')}
    with (TRAIN/'review.csv').open(encoding='utf-8-sig',newline='') as stream: reviews=list(csv.DictReader(stream))
    if len(reviews)!=24 or {r['id'] for r in reviews}!=set(draft) or len({r['id'] for r in reviews})!=24:
        raise ValueError('Training review must contain all 24 unique cases.')
    kept=[];changes=[];excluded=[]
    for row in reviews:
        if row['human_reviewed'].strip().lower()!='true':raise ValueError('Training review incomplete')
        decision=row['review_decision'].strip().lower()
        if decision not in ('','keep','change','exclude'):raise ValueError('Use notes for explanatory text.')
        if decision=='exclude':excluded.append(row['id']);continue
        if row['nli_label'] not in ('entailment','contradiction','neutral'):raise ValueError('Invalid training label')
        for field in ('context','response','group','nli_label'):
            if row[field]!=draft[row['id']][field]:changes.append({'id':row['id'],'field':field,'old':draft[row['id']][field],'new':row[field]})
        kept.append({**row,'human_reviewed':True,'purpose':'reviewed training-only candidate; not yet merged or trained'})
    content=''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in kept)
    frozen=TRAIN/'reviewed.jsonl'
    if frozen.exists() and frozen.read_text(encoding='utf-8')!=content:raise ValueError('Frozen training data differs')
    frozen.write_text(content,encoding='utf-8')
    (TRAIN/'review_confirmation.json').write_text(json.dumps({'reviewed':len(kept),'excluded':excluded,'changes':changes,
        'review_sha256':hashlib.sha256((TRAIN/'review.csv').read_bytes()).hexdigest(),
        'frozen_sha256':hashlib.sha256(frozen.read_bytes()).hexdigest(),
        'note':'Human review is user-confirmed; independent reviewer identity not recorded.'},indent=2),encoding='utf-8')
    validation=[]
    for group,context,claims in GROUPS:
        for label,claim in claims:
            validation.append({'id':f'hard-validation-{len(validation)+1:03}',
                'group':'hard-meaning-validation-'+group,'context':context,'response':claim,
                'suggested_nli_label':label,'nli_label':label,'human_reviewed':False,
                'review_decision':'','notes':'','source':'Assistant-authored synthetic validation draft; no external document',
                'purpose':'validation only; never training'})
    # Also check established splits; disjoint context hashes are not a claim of semantic independence.
    old=ROOT/'training_data/lecture_domain_mix_v1'
    audit=audit_splits({'target_training':kept,'target_validation':validation,
        'previous_training':read_examples(old/'train.jsonl'),
        'existing_validation':read_examples(old/'validation.jsonl'),
        'existing_guard':read_examples(old/'paraphrase_validation.jsonl'),
        'reserved_test':read_examples(old/'test.jsonl')})
    reserved=[ROOT/'heldout_test.jsonl',ROOT/'evaluation/meaning_controls_v1/reviewed.jsonl',
              ROOT/'training_data/source_identity_validation_draft/reviewed.jsonl']
    for path in reserved:
        for line in path.read_text(encoding='utf-8-sig').splitlines():
            if not line.strip():continue
            row=json.loads(line);context=row.get('context',row.get('evidence'))
            if any(text_key(context)==text_key(v['context']) for v in validation):raise ValueError('Reserved context overlaps')
    OUT.mkdir()
    (OUT/'draft.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in validation),encoding='utf-8')
    with (OUT/'review.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(validation[0]));writer.writeheader();writer.writerows(validation)
    (OUT/'manifest.json').write_text(json.dumps({'audit':audit,
        'note':'Synthetic validation with different contexts but related failure categories. Not an independent real-document final test. No validation predictions yet. Training and validation are not merged.',
        'frozen_training_sha256':hashlib.sha256(frozen.read_bytes()).hexdigest()},indent=2),encoding='utf-8')
    print('Frozen training pairs:',len(kept))
    print('Validation pairs awaiting review:',len(validation))
    print(OUT/'review.csv')


if __name__=='__main__':main()
