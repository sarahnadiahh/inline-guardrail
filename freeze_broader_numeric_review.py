"""Freeze reviewed WANLI numeric candidates, retaining published labels and edits."""
import csv
import json
from collections import Counter
from pathlib import Path

from compare_hard_meaning_pilot import sha

ROOT=Path(__file__).resolve().parent
DIRECTORY=ROOT/'training_data/wanli_numeric_review_v1'


def main():
    review=DIRECTORY/'review.csv'
    original={r['id']:r for r in map(json.loads,(DIRECTORY/'draft.jsonl').read_text(encoding='utf-8').splitlines())}
    with review.open(encoding='utf-8-sig',newline='') as f:
        rows=[r for r in csv.DictReader(f) if any(str(v or '').strip() for v in r.values())]
    if len(rows)!=len(original) or {r['id'] for r in rows}!=set(original):raise ValueError('Review every draft ID exactly once.')
    approved=[];changes=[];excluded=[];normalizations=[]
    for row in rows:
        old=original[row['id']]
        if row['human_reviewed'].strip().lower()!='true':raise ValueError('Incomplete human review.')
        if row['nli_label'] not in ('entailment','contradiction','neutral'):raise ValueError('Invalid NLI label.')
        for key in ('group','context','response','published_nli_label','source','source_id','seed_pair_id','purpose','license','source_url'):
            if str(old[key])!=str(row[key]):raise ValueError(f'Unexpected source/provenance edit: {row["id"]}/{key}')
        decision=row['review_decision'].strip().lower()
        if decision not in ('','keep','change','exclude'):
            # Preserve the user's explicit rationale when a label edit identifies intent.
            if row['nli_label']==old['nli_label']:raise ValueError('Unclear review decision; use notes for explanations.')
            rationale=row['review_decision'].strip()
            row['notes']='; '.join(s for s in (row['notes'].strip(),rationale) if s)
            normalizations.append(dict(id=row['id'],original_review_decision=rationale,normalized_review_decision='change'))
            decision='change'
        if decision=='exclude':
            if not row['notes'].strip():raise ValueError('Explain exclusions.')
            excluded.append(row['id']);continue
        if row['numeric_relation_relevant'].strip().lower()!='true':raise ValueError('Numeric relevance unconfirmed.')
        if row['nli_label']!=old['nli_label']:
            if decision!='change' or not row['notes'].strip():raise ValueError('Explain label changes.')
            changes.append(dict(id=row['id'],published_label=old['nli_label'],reviewed_label=row['nli_label'],reason=row['notes']))
        row['review_decision']=decision or 'keep'
        row['human_reviewed']=row['numeric_relation_relevant']=True
        row['source_id']=int(row['source_id'])
        approved.append(row)
    if len({r['group'] for r in approved})!=len(approved):raise ValueError('Seed components must remain distinct.')
    targets=[ROOT/'training_data/event_number_mix_v1'/name for name in ('train.jsonl','validation.jsonl','paraphrase_validation.jsonl','test.jsonl')]
    protected_contexts=set();protected_seeds=set()
    for path in targets:
        for line in path.read_text(encoding='utf-8').splitlines():
            row=json.loads(line)
            from train_nli import text_key
            protected_contexts.add(text_key(row['context']))
            if row.get('seed_pair_id'):protected_seeds.add(str(row['seed_pair_id']))
    if any(text_key(r['context']) in protected_contexts or str(r['seed_pair_id']) in protected_seeds for r in approved):raise ValueError('Existing experiment overlap.')
    payload=''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in approved)
    target=DIRECTORY/'reviewed.jsonl'
    if target.exists() and target.read_text(encoding='utf-8')!=payload:raise ValueError('Preserve previous frozen review.')
    target.write_text(payload,encoding='utf-8')
    record=dict(approved=len(approved),excluded=excluded,changes=changes,field_normalizations=normalizations,
        labels=dict(Counter(r['nli_label'] for r in approved)),unique_contexts=len({r['context'] for r in approved}),
        review_sha256=sha(review),frozen_sha256=sha(target),partition='training only',
        note='User-reviewed labels; published labels retained. Original review CSV not edited. No model scoring used for review. Current experiment contexts and seeds excluded.')
    (DIRECTORY/'review_confirmation.json').write_text(json.dumps(record,indent=2),encoding='utf-8')
    print(json.dumps(record,indent=2))


if __name__=='__main__':main()
