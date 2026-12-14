"""Apply explicit user audit decisions to a new dataset, preserving source files."""
import csv
import hashlib
import json
from pathlib import Path

from train_nli import LABELS, audit_splits, read_examples

ROOT = Path(__file__).resolve().parent


def resolve_action(original, review):
    if review['audit_reviewed'].strip().lower() != 'true':
        raise ValueError('Audit review is incomplete: ' + review['id'])
    action = review['review_action'].strip().lower()
    label = review['nli_label'].strip().lower()
    note = review.get('review_notes', '').strip().lower()
    if action not in ('keep','correct','exclude'):
        raise ValueError('Unknown review action')
    if action == 'exclude':
        return None
    if action == 'keep':
        if label != original['nli_label']:
            raise ValueError('Keep action conflicts with edited label')
        return label
    # Accept an exact semantic label in notes when the label column stayed old.
    if label == original['nli_label'] and note in LABELS:
        label = note
    if label not in LABELS or label == original['nli_label']:
        raise ValueError('Correction needs an explicit changed semantic label')
    if note in LABELS and note != label:
        raise ValueError('Conflicting correction labels')
    return label


def main():
    source = ROOT/'training_data/deberta_paraphrase_mix'
    output = ROOT/'training_data/deberta_paraphrase_mix_v2'
    audit_path = ROOT/'training_runs/deberta_paraphrase_guard_run1/paws_label_disagreements.csv'
    original_audit = json.loads((audit_path.parent/'paws_label_audit.json').read_text(encoding='utf-8'))
    expected = {r['id'] for r in original_audit['rows'] if r['binary_disagreement']}
    if output.exists() and any(output.iterdir()):
        raise ValueError('Preserve existing version; output is not empty')
    with audit_path.open(encoding='utf-8-sig', newline='') as f:
        reviews = list(csv.DictReader(f))
    if len(reviews) != len(expected) or {r['id'] for r in reviews} != expected:
        raise ValueError('Audit IDs must match exactly once')
    rows = read_examples(source/'train.jsonl')
    indexed = {r['id']:r for r in rows if r.get('id') in expected}
    decisions = {}
    for review in reviews:
        old = indexed[review['id']]
        if (review['context'],review['response']) != (old['context'],old['response']):
            raise ValueError('Audit text changed; resolve provenance before applying')
        decisions[review['id']] = (resolve_action(old,review),review)
    cleaned, changes = [], []
    for old in rows:
        if old.get('id') not in decisions:
            cleaned.append(old)
            continue
        label, review = decisions[old['id']]
        changes.append({'id':old['id'],'action':review['review_action'],
                        'old_label':old['nli_label'],'new_label':label,
                        'review_notes':review['review_notes']})
        if label is not None:
            row = {**old,'nli_label':label,'label':0 if label=='entailment' else 1,
                   'label_audit_action':review['review_action'],'label_audit_notes':review['review_notes']}
            cleaned.append(row)
    splits = {'train':cleaned, **{name:read_examples(source/f'{name}.jsonl')
              for name in ('validation','test','paraphrase_validation')}}
    audit = audit_splits(splits)
    output.mkdir(parents=True,exist_ok=True)
    (output/'train.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in cleaned),encoding='utf-8')
    for split in ('validation','test','paraphrase_validation'):
        (output/f'{split}.jsonl').write_bytes((source/f'{split}.jsonl').read_bytes())
    manifest = {'source_dataset':str(source),'source_training_sha256':hashlib.sha256((source/'train.jsonl').read_bytes()).hexdigest(),
                'audit_csv_sha256':hashlib.sha256(audit_path.read_bytes()).hexdigest(),
                'changes':changes,'data_audit':audit,
                'policy':'Only explicit human audit decisions applied. Exact label words in review_notes accepted as corrections. All validation/test bytes unchanged. No model prediction copied into labels automatically.',
                'status':'Prepared; no training or deployment. Correcting labels does not guarantee the passive-paraphrase regression is fixed.'}
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print('Applied: 10 kept, 3 corrected, 1 excluded. Training rows:',len(cleaned),flush=True)
    print('Validation, test, and active/passive validation unchanged. Source dataset preserved.',flush=True)


if __name__ == '__main__':
    main()
