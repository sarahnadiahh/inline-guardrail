"""Freeze reviewed event-number training candidates with provenance checks."""
import csv
import json
from collections import Counter
from pathlib import Path

from compare_hard_meaning_pilot import sha

ROOT=Path(__file__).resolve().parent
DIRECTORY=ROOT/'training_data/event_number_training_draft_v1'


def main():
    draft={r['id']:r for r in map(json.loads,(DIRECTORY/'draft.jsonl').read_text(encoding='utf-8').splitlines())}
    review=DIRECTORY/'review.csv'
    with review.open(encoding='utf-8-sig',newline='') as f:
        rows=[r for r in csv.DictReader(f) if any(str(v or '').strip() for v in r.values())]
    if len(rows)!=len(draft) or {r['id'] for r in rows}!=set(draft):raise ValueError('Review every ID exactly once.')
    approved=[];changes=[];excluded=[]
    for row in rows:
        original=draft[row['id']]
        if row['human_reviewed'].strip().lower()!='true':raise ValueError('Incomplete human review.')
        decision=row['review_decision'].strip().lower()
        if decision not in ('','keep','change','exclude'):raise ValueError('Invalid review decision.')
        if row['nli_label'] not in ('entailment','contradiction','neutral'):raise ValueError('Invalid NLI label.')
        for key in ('group','binding_family','filename','source_example_id','source_sha256','purpose'):
            if row[key]!=original[key]:raise ValueError(f'Provenance changed: {key}')
        edits={k:dict(before=original[k],after=row[k]) for k in ('context','response','nli_label','page') if str(original[k])!=row[k]}
        if edits:
            if decision!='change' or not row['notes'].strip():raise ValueError('Explain edits and mark change.')
            changes.append(dict(id=row['id'],edits=edits))
        if decision=='exclude':
            if not row['notes'].strip():raise ValueError('Explain exclusions.')
            excluded.append(row['id']);continue
        if row['extraction_ok'].strip().lower()!='true':raise ValueError('Extraction unconfirmed.')
        if not row['context'].strip() or not row['response'].strip():raise ValueError('Empty pair.')
        row['page']=int(row['page']);row['human_reviewed']=row['extraction_ok']=True
        approved.append(row)
    if len({(r['context'],r['response']) for r in approved})!=len(approved):raise ValueError('Duplicate pair.')
    target=DIRECTORY/'reviewed.jsonl'
    payload=''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in approved)
    if target.exists() and target.read_text(encoding='utf-8')!=payload:raise ValueError('Preserve frozen review.')
    target.write_text(payload,encoding='utf-8')
    record=dict(approved=len(approved),excluded=excluded,changes=changes,
        labels=dict(Counter(r['nli_label'] for r in approved)),unique_contexts=len({r['context'] for r in approved}),
        review_sha256=sha(review),frozen_sha256=sha(target),partition='training only',
        note='User-confirmed labels and extraction. Known training excerpts are reused. No independent validation created, no training performed, no improvement established.')
    (DIRECTORY/'review_confirmation.json').write_text(json.dumps(record,indent=2),encoding='utf-8')
    print(json.dumps(record,indent=2))


if __name__=='__main__':main()
