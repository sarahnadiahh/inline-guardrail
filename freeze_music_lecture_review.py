"""Validate and freeze the user's reviewed music training draft."""
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DIRECTORY = ROOT/'training_data/music_lecture_training_draft_v1'


def main():
    draft = {r['id']: r for r in map(json.loads, (DIRECTORY/'draft.jsonl').read_text(encoding='utf-8').splitlines())}
    review = DIRECTORY/'review.csv'
    with review.open(encoding='utf-8-sig', newline='') as f:
        rows = [r for r in csv.DictReader(f) if any(str(v or '').strip() for v in r.values())]
    if len(rows) != len(draft) or {r['id'] for r in rows} != set(draft):
        raise ValueError('Review every draft ID exactly once.')
    approved, changes, excluded = [], [], []
    for row in rows:
        original = draft[row['id']]
        if row['human_reviewed'].strip().lower() != 'true':
            raise ValueError(f"Incomplete review: {row['id']}")
        decision = row['review_decision'].strip().lower()
        if decision not in ('', 'keep', 'change', 'exclude'):
            raise ValueError('Invalid review decision.')
        if row['nli_label'] not in ('entailment', 'contradiction', 'neutral'):
            raise ValueError('Invalid NLI label.')
        for key in ('group', 'filename', 'source_sha256', 'source', 'purpose'):
            if row[key] != original[key]:
                raise ValueError(f'Unexpected provenance change: {key}')
        edits = {k: {'before': original[k], 'after': row[k]} for k in
                 ('context', 'response', 'nli_label', 'page') if str(original[k]) != row[k]}
        if edits:
            if decision != 'change' or not row['notes'].strip():
                raise ValueError('Explain edited examples and mark change.')
            changes.append({'id': row['id'], 'edits': edits})
        if decision == 'exclude':
            if not row['notes'].strip():
                raise ValueError('Explain exclusions.')
            excluded.append(row['id'])
            continue
        if not row['context'].strip() or not row['response'].strip():
            raise ValueError('Empty evidence or claim.')
        row['page'] = int(row['page'])
        row['human_reviewed'] = True
        approved.append(row)
    payload = ''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in approved)
    target = DIRECTORY/'reviewed.jsonl'
    if target.exists() and target.read_text(encoding='utf-8') != payload:
        raise ValueError('Preserve the existing frozen review.')
    target.write_text(payload, encoding='utf-8')
    record = dict(approved=len(approved), excluded=excluded, changes=changes,
                  labels=dict(Counter(r['nli_label'] for r in approved)),
                  review_sha256=hashlib.sha256(review.read_bytes()).hexdigest(),
                  frozen_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
                  partition='training only',
                  note='User-confirmed review flags; not independent historical fact checking. No model scoring or training performed.')
    (DIRECTORY/'review_confirmation.json').write_text(json.dumps(record, indent=2), encoding='utf-8')
    print(json.dumps(record, indent=2))


if __name__ == '__main__':
    main()
