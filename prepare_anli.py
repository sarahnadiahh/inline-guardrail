"""Download official ANLI v1.0 and prepare a reproducible, balanced round subset."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import zipfile

import requests
from train_nli import text_key, audit_splits

ROOT = Path(__file__).resolve().parent
URL = 'https://dl.fbaipublicfiles.com/anli/anli_v1.0.zip'
LABEL_MAP = {'e': 'entailment', 'n': 'neutral', 'c': 'contradiction'}


def convert(row, split):
    label = LABEL_MAP.get(row.get('label'))
    if label is None:
        raise ValueError(f'Unknown ANLI label: {row.get("label")!r}')
    premise = row.get('premise', row.get('context', ''))
    if not premise.strip() or not row.get('hypothesis', '').strip():
        raise ValueError('ANLI premise/hypothesis must be nonempty.')
    return {'group': 'anli-premise-' + text_key(premise), 'context': premise,
            'response': row['hypothesis'], 'nli_label': label,
            'source': 'ANLI v1.0', 'source_split': split, 'source_uid': row.get('uid')}


def download(path):
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix('.zip.part')
    print('Downloading the official ANLI archive...', flush=True)
    with requests.get(URL, stream=True, timeout=(15, 120)) as response:
        response.raise_for_status()
        total = 0
        with partial.open('wb') as target:
            for block in response.iter_content(1024 * 1024):
                total += len(block)
                if total > 100 * 1024 * 1024:
                    raise ValueError('Unexpectedly large ANLI archive; stopped download.')
                target.write(block)
    if not zipfile.is_zipfile(partial):
        raise ValueError('Downloaded file is not a ZIP archive.')
    partial.replace(path)


def disjoint_splits(raw):
    """Preserve published split assignments, dropping overlaps from lower priority splits."""
    cleaned = {}; reserved = set(); stats = {}
    for name in ('test', 'validation', 'train'):
        rows = []; pairs = set(); removed = 0
        for row in raw[name]:
            context = text_key(row['context'])
            pair = (context, text_key(row['response']))
            if context in reserved or pair in pairs:
                removed += 1; continue
            pairs.add(pair); rows.append(row)
        reserved.update(text_key(row['context']) for row in rows)
        cleaned[name] = rows; stats[name] = removed
    return cleaned, stats


def balanced_subset(rows, size, tokenizer, seed):
    if size < 3 or size % 3:
        raise ValueError('Subset sizes must be positive multiples of three.')
    candidates = list(rows); random.Random(seed).shuffle(candidates)
    per_class = size // 3; counts = Counter(); selected = []; too_long = 0
    for row in candidates:
        label = row['nli_label']
        if counts[label] >= per_class:
            continue
        if len(tokenizer(row['context'], row['response'], truncation=False)['input_ids']) > 512:
            too_long += 1; continue
        selected.append(row); counts[label] += 1
        if len(selected) == size:
            return selected, too_long
    raise ValueError(f'Not enough eligible rows for size {size}; collected {dict(counts)}. Choose a smaller size.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--round', type=int, choices=[1, 2, 3], default=1)
    parser.add_argument('--train-size', type=int, default=1500)
    parser.add_argument('--validation-size', type=int, default=300)
    parser.add_argument('--test-size', type=int, default=300)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--archive', type=Path, default=ROOT / 'training_data/_cache/anli_v1.0.zip')
    parser.add_argument('--output', type=Path, default=ROOT / 'training_data/anli_r1')
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        parser.error('Output folder is not empty. Choose a new --output to preserve prepared data.')
    for size in (args.train_size, args.validation_size, args.test_size):
        if size < 3 or size % 3:
            parser.error('Sizes must be positive multiples of three.')
    download(args.archive)
    raw = {}; invalid_rows = {}
    with zipfile.ZipFile(args.archive) as archive:
        for name, original in [('train', 'train'), ('validation', 'dev'), ('test', 'test')]:
            suffix = f'/R{args.round}/{original}.jsonl'.lower()
            members = [n for n in archive.namelist() if ('/' + n).lower().endswith(suffix)]
            if len(members) != 1:
                raise ValueError(f'Cannot uniquely find round {args.round} {original} in the archive.')
            raw[name] = []; invalid_rows[name] = 0
            for line in archive.read(members[0]).decode('utf-8').splitlines():
                if not line.strip():
                    continue
                try:
                    raw[name].append(convert(json.loads(line), f'{original}_r{args.round}'))
                except ValueError:
                    invalid_rows[name] += 1
    cleaned, overlaps = disjoint_splits(raw)
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained('cross-encoder/nli-distilroberta-base', local_files_only=True)
    splits = {}; long_counts = {}
    sizes = {'train': args.train_size, 'validation': args.validation_size, 'test': args.test_size}
    for index, name in enumerate(('train', 'validation', 'test')):
        splits[name], long_counts[name] = balanced_subset(cleaned[name], sizes[name], tokenizer, args.seed + index)
    audit = audit_splits(splits)
    args.output.mkdir(parents=True, exist_ok=True)
    for name, rows in splits.items():
        (args.output / f'{name}.jsonl').write_text('\n'.join(json.dumps(r, ensure_ascii=False) for r in rows) + '\n', encoding='utf-8')
    manifest = {'source_url': URL, 'version': '1.0', 'round': args.round, 'seed': args.seed,
                'archive_sha256': hashlib.sha256(args.archive.read_bytes()).hexdigest(), 'label_mapping': LABEL_MAP,
                'audit': audit, 'removed_overlap_or_duplicate_rows': overlaps, 'overlength_candidates_skipped': long_counts,
                'invalid_or_empty_rows_skipped': invalid_rows,
                'sampling': 'seeded class-balanced subset, not full ANLI benchmark',
                'grouping': 'Exact normalized premise hash, not verified source-document identity.',
                'license': 'CC BY-NC 4.0; see official ANLI repository license.'}
    (args.output / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(json.dumps(audit, indent=2)); print(f'Ready: {args.output}', flush=True)


if __name__ == '__main__':
    main()
