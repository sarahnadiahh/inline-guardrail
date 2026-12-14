"""Select unused numerical WANLI training candidates without model scoring."""
import csv
import json
import random
import re
from collections import Counter
from pathlib import Path

from compare_hard_meaning_pilot import sha
from prepare_wanli_hans import components
from train_nli import LABELS, text_key

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'training_data/wanli_numeric_review_v1'
CACHE=ROOT/'training_data/_cache'
NUMBER=re.compile(r'\b(?:\d+(?:[.,]\d+)*|zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand|million|billion)\b',re.I)


def main():
    if OUT.exists():raise ValueError('Preserve the previous candidate selection.')
    paths=dict(train=CACHE/'wanli_train.jsonl',test=CACHE/'wanli_test.jsonl')
    raw={k:[json.loads(s) for s in p.read_text(encoding='utf-8').splitlines() if s.strip()] for k,p in paths.items()}
    all_rows=raw['train']+raw['test']
    groups=components(all_rows)
    blocked_groups=set(groups[len(raw['train']):])
    known_contexts=set();known_seeds=set();protected={}
    for folder in (ROOT/'training_data',ROOT/'evaluation'):
        for path in sorted(folder.rglob('*.jsonl')):
            if '_cache' in path.parts:continue
            protected[str(path.relative_to(ROOT))]=sha(path)
            for line in path.read_text(encoding='utf-8-sig').splitlines():
                if not line.strip():continue
                row=json.loads(line)
                context=row.get('context',row.get('evidence',''))
                if context:known_contexts.add(text_key(context))
                if row.get('seed_pair_id'):known_seeds.add(str(row['seed_pair_id']))
    if (ROOT/'heldout_test.jsonl').exists():
        path=ROOT/'heldout_test.jsonl';protected[path.name]=sha(path)
        for line in path.read_text(encoding='utf-8').splitlines():
            row=json.loads(line);known_contexts.add(text_key(row.get('context',row.get('evidence',''))))
    for row,group in zip(all_rows,groups):
        if text_key(row['premise']) in known_contexts or str(row['pairID']) in known_seeds:blocked_groups.add(group)
    pool=[]
    for row,group in zip(raw['train'],groups):
        if group in blocked_groups:continue
        premise_numbers=NUMBER.findall(row['premise']);claim_numbers=NUMBER.findall(row['hypothesis'])
        if not premise_numbers or not claim_numbers:continue
        if len({x.lower() for x in premise_numbers+claim_numbers})<2:continue
        if len(row['premise'].split())>120 or len(row['hypothesis'].split())>70:continue
        pool.append((row,group,premise_numbers,claim_numbers))
    counts=Counter(r[0]['gold'] for r in pool)
    rng=random.Random(42);rng.shuffle(pool)
    selected=[];used=set();selected_counts=Counter()
    for label in LABELS:
        for row,group,pn,hn in pool:
            if row['gold']!=label or group in used or selected_counts[label]>=30:continue
            used.add(group);selected_counts[label]+=1
            selected.append(dict(id=f'wanli-numeric-{len(selected)+1:03}',group=group,
                context=row['premise'],response=row['hypothesis'],published_nli_label=label,
                nli_label=label,premise_number_tokens='; '.join(pn),claim_number_tokens='; '.join(hn),
                numeric_relation_relevant='',human_reviewed=False,review_decision='',notes='',
                source='WANLI official training split',source_id=row['id'],seed_pair_id=str(row['pairID']),
                source_genre=row['genre'],purpose='training candidate only; not an independent evaluation',
                license='CC BY 4.0',source_url='https://huggingface.co/datasets/alisawuffles/WANLI'))
    if min(selected_counts.values(),default=0)<10 or set(selected_counts)!=set(LABELS):raise ValueError('Insufficient diverse candidates; inspect inventory instead of oversampling.')
    assert len({r['group'] for r in selected})==len(selected)
    assert all(text_key(r['context']) not in known_contexts for r in selected)
    OUT.mkdir(parents=True)
    (OUT/'draft.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in selected),encoding='utf-8')
    with (OUT/'review.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(selected[0]));writer.writeheader();writer.writerows(selected)
    manifest=dict(source='WANLI',source_url='https://huggingface.co/datasets/alisawuffles/WANLI',
        license='CC BY 4.0 (publisher dataset card)',source_sha256={k:sha(p) for k,p in paths.items()},
        candidate_pool=len(pool),pool_labels=dict(counts),selected=len(selected),selected_labels=dict(selected_counts),
        unique_contexts=len({r['context'] for r in selected}),unique_seed_components=len(used),seed=42,
        protected_files_sha256=protected,
        selection='Official training split only; require numeric expressions in both texts and at least two distinct number tokens across the pair. Exclude every connected seed/context component touching official test or any locally prepared context/seed. Choose up to 30 per label with one pair per connected component. No predictions or difficulty-based selection.',
        limitations='Heuristic number detection does not prove event-number reasoning. Number words such as one may be nonnumeric in context. Published labels can be ambiguous and require review. Local novelty does not prove absence from base-model pretraining. No training mixture is changed until review.',
        equate_policy='EQUATE is a publisher-designated quantitative evaluation benchmark; not imported into training.',
        equate_url='https://github.com/AbhilashaRavichander/EQUATE')
    (OUT/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    (OUT/'REVIEW.txt').write_text(
        'Review the published three-way label against the ENTIRE context and claim. Do not automatically trust either label or number detection.\n'
        'Set numeric_relation_relevant=TRUE if numeric amounts, dates, ordering, or event-number associations are relevant to the inference.\n'
        'For an irrelevant, ambiguous, malformed, or unsuitable case, use review_decision=exclude and explain in notes.\n'
        'For a wrong published label, set the corrected nli_label, review_decision=change, and explain in notes. The published label remains preserved.\n'
        'Set human_reviewed=TRUE only after checking each row. Keep blank if uncertain.\n'
        'Rows are training candidates, not validation or final-test data. No model scoring or training has started.\n',encoding='utf-8')
    print(json.dumps({k:manifest[k] for k in ['candidate_pool','pool_labels','selected','selected_labels','unique_contexts','unique_seed_components']},indent=2),flush=True)
    print('Prepared:',OUT/'review.csv',flush=True)


if __name__=='__main__':main()
