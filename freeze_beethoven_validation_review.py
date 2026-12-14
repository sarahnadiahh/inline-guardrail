"""Freeze confirmed Beethoven development labels and audit the document split."""
import csv
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DIRECTORY = ROOT/'training_data/beethoven_validation_draft_v1'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    global DIRECTORY
    parser = argparse.ArgumentParser()
    parser.add_argument('--directory', type=Path, default=DIRECTORY)
    args = parser.parse_args()
    DIRECTORY = args.directory.resolve()
    draft = {r['id']: r for r in map(json.loads, (DIRECTORY/'draft.jsonl').read_text(encoding='utf-8').splitlines())}
    review = DIRECTORY/'review.csv'
    with review.open(encoding='utf-8-sig', newline='') as f:
        rows = [r for r in csv.DictReader(f) if any(str(v or '').strip() for v in r.values())]
    if len(rows) != len(draft) or {r['id'] for r in rows} != set(draft):
        raise ValueError('Every draft ID must be reviewed exactly once.')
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
        provenance_keys = ('group', 'filename', 'source_sha256', 'purpose')
        provenance_keys += tuple(k for k in ('source', 'extraction_method') if k in original)
        for key in provenance_keys:
            if row[key] != original[key]:
                raise ValueError(f'Unexpected provenance change: {key}')
        edits = {k: {'before': original[k], 'after': row[k]} for k in
                 ('context', 'response', 'nli_label', 'page') if str(original[k]) != row[k]}
        if edits:
            if decision != 'change' or not row['notes'].strip():
                raise ValueError('Explain edits and mark change.')
            changes.append({'id': row['id'], 'edits': edits})
        if decision == 'exclude':
            if not row['notes'].strip():
                raise ValueError('Explain exclusions.')
            excluded.append(row['id'])
            continue
        if row['extraction_ok'].strip().lower() != 'true':
            raise ValueError(f"Extraction not confirmed: {row['id']}")
        if not row['context'].strip() or not row['response'].strip():
            raise ValueError('Empty evidence or claim.')
        row['page'] = int(row['page'])
        row['human_reviewed'] = row['extraction_ok'] = True
        approved.append(row)
    training_path = ROOT/'training_data/music_lecture_training_draft_v1/reviewed.jsonl'
    training = [json.loads(line) for line in training_path.read_text(encoding='utf-8').splitlines()]
    for key in ('filename', 'source_sha256', 'group', 'context'):
        if {r[key] for r in training} & {r[key] for r in approved}:
            raise ValueError(f'Train/validation overlap: {key}')
    sources = json.loads((ROOT/'training_data/new_lecture_sources_v1/sources.json').read_text(encoding='utf-8'))
    reserved = next(r for r in sources if r['proposed_partition']=='reserved_test')
    if reserved['sha256'] in {r['source_sha256'] for r in training+approved}:
        raise ValueError('Reserved test document reused.')
    payload = ''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in approved)
    target = DIRECTORY/'reviewed.jsonl'
    if target.exists() and target.read_text(encoding='utf-8') != payload:
        raise ValueError('Preserve the previous frozen review.')
    target.write_text(payload, encoding='utf-8')
    record = dict(approved=len(approved), excluded=excluded, changes=changes,
                  labels=dict(Counter(r['nli_label'] for r in approved)),
                  review_sha256=digest(review), frozen_sha256=digest(target),
                  training_sha256=digest(training_path), training_examples=len(training),
                  split_checks='No document hash, filename, group, or exact context overlap with new training examples.',
                  partition='development validation only',
                  note='User-confirmed labels and extraction flags; no model scoring or training. Reserved test text not accessed.')
    (DIRECTORY/'review_confirmation.json').write_text(json.dumps(record, indent=2), encoding='utf-8')
    print(json.dumps(record, indent=2))


if __name__ == '__main__':
    main()
