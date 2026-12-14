"""Prepare a small PAWS review worksheet, not an automatically relabeled NLI dataset."""
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import random

import requests
from train_nli import text_key

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'training_data/paws_review_pilot'
DATASET = 'google-research-datasets/paws'


def fetch(split):
    cache = ROOT / f'training_data/_cache/paws_{split}_first100.json'
    url = 'https://datasets-server.huggingface.co/rows'
    params = {'dataset':DATASET,'config':'labeled_final','split':split,'offset':0,'length':100}
    if not cache.exists():
        response = requests.get(url, params=params, timeout=(15,60))
        response.raise_for_status()
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(response.json()), encoding='utf-8')
    data = json.loads(cache.read_text(encoding='utf-8'))
    assert len(data['rows']) == 100
    assert all(not item.get('truncated_cells') for item in data['rows'])
    return data, {'url':url,'parameters':params,'sha256':hashlib.sha256(cache.read_bytes()).hexdigest()}


def sentence_keys(row):
    return {text_key(row['sentence1']),text_key(row['sentence2'])}


def sample(rows, per_label, seed):
    rows = list(rows)
    random.Random(seed).shuffle(rows)
    counts = Counter(); result = []; seen = set()
    for row in rows:
        label = row['label']
        if label not in (0,1):
            raise ValueError('Unknown PAWS label')
        key = tuple(sorted(sentence_keys(row)))
        if key in seen or counts[label] >= per_label:
            continue
        seen.add(key); counts[label] += 1; result.append(row)
    if len(result) != 2 * per_label:
        raise ValueError('Not enough unique balanced pairs in review pool')
    return result


def main():
    if OUT.exists() and any(OUT.iterdir()):
        raise RuntimeError('Preserve existing review edits; output is not empty')
    pools = {}; provenance = {}
    for split in ('train','validation'):
        raw, provenance[split] = fetch(split)
        pools[split] = [item['row'] for item in raw['rows']]
    # Conservative within the downloaded pool: reserve all linked sentence
    # components touching validation, including chains via training examples.
    reserved = set().union(*(sentence_keys(row) for row in pools['validation']))
    changed = True
    while changed:
        before = len(reserved)
        for row in pools['train']:
            keys = sentence_keys(row)
            if keys & reserved:
                reserved.update(keys)
        changed = len(reserved) != before
    train = [row for row in pools['train'] if not sentence_keys(row) & reserved]
    selected = {'train':sample(train,15,842), 'validation':sample(pools['validation'],6,843)}
    rows = []
    for split, examples in selected.items():
        for row in examples:
            rows.append({'id':f'paws-{split}-{row["id"]}', 'split':split,
                         'context':row['sentence1'], 'response':row['sentence2'],
                         'paws_label':row['label'],
                         'suggested_nli_label':'entailment' if row['label']==1 else '',
                         'nli_label':'', 'human_reviewed':False, 'review_notes':''})
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / 'review.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    (OUT / 'draft_pairs.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows),encoding='utf-8')
    manifest = {'dataset':DATASET,'configuration':'labeled_final','sources':provenance,
                'review_rows':{split:len(examples) for split,examples in selected.items()},
                'nli_label_policy':'Blank until directional human review. PAWS 0 is never automatically BLOCK, contradiction, or neutral. PAWS 1 suggests entailment but still requires review.',
                'split_policy':'Preserve public train/validation assignments; exclude connected exact-sentence overlap within the downloaded 100-row pools.',
                'limitations':'Small first-100-row pools, not representative random corpus samples. Original Wikipedia article grouping and connections outside these pools are unknown. Before training, broader overlap/grouping checks are required. Test not downloaded or scored.',
                'status':'Review worksheet only; no NLI training file created. No model training or deployment.',
                'license_source':'https://huggingface.co/datasets/google-research-datasets/paws/blob/main/README.md'}
    (OUT / 'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print('Prepared 30 training-candidate rows + 12 validation-candidate rows for directional review. No training started.')


if __name__ == '__main__':
    main()
