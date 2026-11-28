"""Prepare small WANLI three-class splits and an evaluation-only binary HANS subset."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random

import requests
from prepare_anli import balanced_subset
from train_nli import LABELS, audit_splits, text_key

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / 'training_data/_cache'
OUT = ROOT / 'training_data/wanli_hans_pilot'
URLS = {
    'wanli_train': 'https://huggingface.co/datasets/alisawuffles/WANLI/resolve/main/train.jsonl',
    'wanli_test': 'https://huggingface.co/datasets/alisawuffles/WANLI/resolve/main/test.jsonl',
    'hans': 'https://raw.githubusercontent.com/tommccoy1/hans/master/heuristics_evaluation_set.jsonl',
}


def fetch(name, url):
    path = CACHE / f'{name}.jsonl'
    if path.exists():
        return path
    CACHE.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix('.part')
    print(f'Downloading {name}...', flush=True)
    with requests.get(url, stream=True, timeout=(15, 60)) as response:
        response.raise_for_status()
        size = 0
        with partial.open('wb') as f:
            for chunk in response.iter_content(1024 * 1024):
                size += len(chunk)
                if size > 100 * 1024 * 1024:
                    raise ValueError('Unexpected download size')
                f.write(chunk)
    partial.replace(path)
    return path


def components(rows):
    """Group connected seed-MNLI IDs and exact normalized premises together."""
    parent = {}
    def find(key):
        parent.setdefault(key, key)
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key
    keys = []
    for row in rows:
        if row['gold'] not in LABELS or not str(row.get('pairID', '')).strip():
            raise ValueError('WANLI needs semantic gold labels and seed pairID')
        context = 'context:' + text_key(row['premise'])
        seed = 'seed:' + str(row['pairID'])
        a, b = find(context), find(seed)
        if a != b:
            parent[max(a,b)] = min(a,b)
        keys.append(context)
    return ['wanli-component-' + text_key(find(key)) for key in keys]


def convert_wanli(row, group):
    return {'group': group, 'context': row['premise'], 'response': row['hypothesis'],
            'nli_label': row['gold'], 'source': 'WANLI', 'source_id': row['id'],
            'seed_pair_id': str(row['pairID'])}


def convert_hans(row):
    if row['gold_label'] not in ('entailment', 'non-entailment'):
        raise ValueError('Unknown HANS label')
    # Non-entailment does not distinguish contradiction from neutral.
    return {'group': 'hans-' + text_key(row['sentence1']), 'context': row['sentence1'],
            'response': row['sentence2'], 'label': 0 if row['gold_label'] == 'entailment' else 1,
            'category': row['subcase'], 'heuristic': row['heuristic'], 'source_id': row['pairID'],
            'source': 'HANS evaluation set', 'purpose': 'Evaluation only; never three-class training'}


def main():
    if OUT.exists() and any(OUT.iterdir()):
        raise RuntimeError('Output exists; preserve the earlier prepared subset')
    paths = {name: fetch(name, url) for name, url in URLS.items()}
    data = {name: [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]
            for name, path in paths.items()}
    all_wanli = data['wanli_train'] + data['wanli_test']
    groups = components(all_wanli)
    official_test_groups = set(groups[len(data['wanli_train']):])
    # Exclude exact contexts already present in local training/development artifacts.
    known = set()
    for pattern in ('**/train.jsonl', '**/reviewed.jsonl'):
        for path in (ROOT / 'training_data').glob(pattern):
            for line in path.read_text(encoding='utf-8-sig').splitlines():
                if line.strip():
                    row = json.loads(line)
                    if row.get('context'):
                        known.add(text_key(row['context']))
    pools = {'train': [], 'validation': [], 'test': []}
    pairs = set()
    removed = 0
    for index, (row, group) in enumerate(zip(all_wanli, groups)):
        pair = (text_key(row['premise']), text_key(row['hypothesis']))
        if pair in pairs or pair[0] in known:
            removed += 1
            continue
        pairs.add(pair)
        if index >= len(data['wanli_train']):
            split = 'test'
        elif group in official_test_groups:
            removed += 1
            continue
        else:
            split = 'validation' if int(text_key(group)[:8],16) % 5 == 0 else 'train'
        pools[split].append(convert_wanli(row, group))
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained('cross-encoder/nli-distilroberta-base', local_files_only=True)
    splits = {name: balanced_subset(pools[name], size, tokenizer, 1729 + index)[0]
              for index, (name, size) in enumerate([('train',1500), ('validation',300), ('test',300)])}
    audit = audit_splits(splits)
    all_contexts = {text_key(r['premise']) for r in all_wanli} | known
    strata = defaultdict(list)
    seen = set()
    for raw in data['hans']:
        row = convert_hans(raw)
        pair = (text_key(row['context']), text_key(row['response']))
        if pair in seen or pair[0] in all_contexts:
            continue
        seen.add(pair)
        strata[row['category']].append(row)
    hans = []
    for category, rows in sorted(strata.items()):
        random.Random('hans-1729-' + category).shuffle(rows)
        if len(rows) < 10:
            raise ValueError('Insufficient HANS examples for ' + category)
        hans.extend(rows[:10])
    assert len(hans) == 300
    OUT.mkdir(parents=True, exist_ok=True)
    for name, rows in {**splits, 'hans_evaluation': hans}.items():
        (OUT / f'{name}.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in rows), encoding='utf-8')
    manifest = {'sources': {name: {'url': URLS[name], 'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                                 'bytes': path.stat().st_size} for name,path in paths.items()},
                'wanli_audit': audit, 'removed_known_contexts_duplicates_or_test_seed_overlap': removed,
                'hans_examples': len(hans), 'hans_labels': dict(Counter(r['label'] for r in hans)),
                'hans_subcases': dict(Counter(r['category'] for r in hans)),
                'split_policy': 'WANLI official test retained; training seed/premise connected components partitioned by fixed hash. Exact known local contexts excluded.',
                'licenses': {'WANLI':'CC BY 4.0 per official dataset card', 'HANS':'MIT per official repository'},
                'limitations': 'Small balanced subsets, not full benchmarks. Seed grouping cannot ensure all semantic independence. Pretrained-model contamination is not ruled out. HANS stays evaluation-only; inspecting it makes it development evidence.'}
    (OUT / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(json.dumps(audit, indent=2), flush=True)
    print('Prepared HANS: 300 binary cases across 30 subcases. No training or evaluation started.', flush=True)


if __name__ == '__main__':
    main()
