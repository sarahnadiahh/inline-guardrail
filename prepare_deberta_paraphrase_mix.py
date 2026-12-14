"""Merge reviewed PAWS into WANLI; reserve active/passive cases for validation."""
import csv
import hashlib
import json
from pathlib import Path
from train_nli import read_examples, audit_splits, text_key

ROOT = Path(__file__).resolve().parent


def reviewed(csv_path, draft_path):
    draft = {r['id']:r for r in map(json.loads,draft_path.read_text(encoding='utf-8').splitlines())}
    with csv_path.open(encoding='utf-8-sig',newline='') as f:
        rows = list(csv.DictReader(f))
    assert len(rows)==len(draft) and len({r['id'] for r in rows})==len(rows)
    result = []
    for row in rows:
        assert row['id'] in draft and row['human_reviewed'].strip().lower()=='true'
        label = row['nli_label'].strip().lower()
        assert label in ('entailment','contradiction','neutral')
        assert row['context'].strip() and row['response'].strip()
        if 'split' in row:
            assert row['split']==draft[row['id']]['split']
        result.append({**row,'nli_label':label,'human_reviewed':True,
                       'group':row.get('group') or 'paws-'+row['id']})
    return result


def main():
    base = ROOT / 'training_data/paws_review_pilot'
    ext = ROOT / 'training_data/paraphrase_review_extension'
    out = ROOT / 'training_data/deberta_paraphrase_mix'
    if out.exists() and any(out.iterdir()):
        raise RuntimeError('Preserve the existing mixture')
    extra = reviewed(ext/'paws_review.csv',ext/'draft_pairs.jsonl')
    guard = reviewed(ext/'active_passive_review.csv',ext/'active_passive_draft.jsonl')
    old = [json.loads(line) for split in ('train','validation')
           for line in (base/f'reviewed_{split}.jsonl').read_text().splitlines()]
    paws = old + extra
    splits = {s:read_examples(ROOT/f'training_data/wanli_hans_pilot/{s}.jsonl')
              for s in ('train','validation','test')}
    for split in ('train','validation'):
        splits[split] += [r for r in paws if r['split']==split]
    splits['paraphrase_validation'] = guard
    parent = {}
    def find(key):
        parent.setdefault(key,key)
        while parent[key]!=key:
            parent[key]=parent[parent[key]]
            key=parent[key]
        return key
    for rows in splits.values():
        for row in rows:
            nodes = ['group:'+row['group'],'text:'+text_key(row['context']),
                     'text:'+text_key(row['response'])]
            for node in nodes[1:]:
                a,b = find(nodes[0]),find(node)
                if a!=b:
                    parent[max(a,b)]=min(a,b)
    for rows in splits.values():
        for row in rows:
            row['original_group']=row['group']
            row['group']='mixture-component-'+text_key(find('group:'+row['group']))
    # Test assignments never move. Remove linked components from lower-priority
    # development/training splits instead of treating them as independent.
    reserved = set(); removed = {}
    for split in ('test','paraphrase_validation','validation','train'):
        before = splits[split]
        splits[split] = [r for r in before if r['group'] not in reserved]
        removed[split] = len(before)-len(splits[split])
        reserved.update(r['group'] for r in splits[split])
    audit = audit_splits(splits)
    out.mkdir(parents=True,exist_ok=True)
    for split, rows in splits.items():
        path = out/f'{split}.jsonl'
        path.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf-8')
        read_examples(path)
    manifest = {'audit':audit,'removed_connected_overlap':removed,'threshold':.5,
                'source_reviews':{str(p):hashlib.sha256(p.read_bytes()).hexdigest()
                                  for p in (base/'review.csv',ext/'paws_review.csv',ext/'active_passive_review.csv')},
                'limitations':'Small reviewed PAWS sample. Exact sentence/seed grouping cannot establish full article independence. Synthetic guard is development validation, not an independent final test. Human semantic labels are preserved, not automatically verified.',
                'status':'No training or deployment. Test already inspected in prior experiments; never claim it is fresh.'}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print(json.dumps(manifest,indent=2),flush=True)


if __name__=='__main__':
    main()
