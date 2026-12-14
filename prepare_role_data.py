"""Add auditable synthetic role pairs to ANLI; does not train or replace a model."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import random

from train_nli import read_examples, audit_splits

ROOT = Path(__file__).resolve().parent
TRAIN_NAMES = ['Alex','Blair','Casey','Drew','Emery','Finley','Harper','Jamie','Kai','Logan']
VALIDATION_NAMES = ['Victoria','Willow','Xavier','Yara','Zane','Bianca','Cedric','Delia','Erin','Felix']
CHALLENGE_NAMES = ['Amara','Basil','Cleo','Dante','Elena','Farid','Greta','Hugo','Iris','Jonas']
ITEMS = ['bicycle','camera','guitar','laptop','notebook','tablet','chess set','suitcase']


def role_triplet(family, a, b, item, validation=False):
    if family == 'sale':
        source = f'In the single sale described, {a} sold a {item} to {b} for 80 dollars.'
        if validation:
            source = f'This purchase had one buyer, {b}, and one seller, {a}. The item sold was a {item}.'
            correct = f'The {item} was sold by {a} to {b} in that purchase.'
            incorrect = f'The {item} was sold by {b} to {a} in that purchase.'
        else:
            correct = f'In that sale, {b} bought the {item} from {a}.'
            incorrect = f'In that sale, {a} bought the {item} from {b}.'
    elif family == 'loan':
        source = f'For the one loan described, {a} lent a {item} to {b} for a week.'
        if validation:
            source = f'The only borrower in this loan was {b}. The lender was {a}, who loaned a {item} for seven days.'
            correct = f'{a} was the lender and {b} was the borrower of the {item} in this loan.'
            incorrect = f'{b} was the lender and {a} was the borrower of the {item} in this loan.'
        else:
            correct = f'For that loan, {b} borrowed the {item} from {a}.'
            incorrect = f'For that loan, {a} borrowed the {item} from {b}.'
    elif family == 'gift':
        source = f'During this single one-way gift exchange, {a} gave a {item} to {b}.'
        if validation:
            source = f'This gift had one donor, {a}, and one recipient, {b}. The gift was a {item}.'
            correct = f'The {item} was given to {b} by {a} in this gift exchange.'
            incorrect = f'The {item} was given to {a} by {b} in this gift exchange.'
        else:
            correct = f'In that exchange, {b} received the {item} from {a}.'
            incorrect = f'In that exchange, {a} received the {item} from {b}.'
    elif family == 'shipment':
        source = f'The only shipment described was a {item} sent by {a} and delivered to {b}.'
        if validation:
            source = f'This delivery had one sender, {a}, and one recipient, {b}. A {item} was delivered.'
            correct = f'{a} sent the {item} to {b} in this delivery.'
            incorrect = f'{b} sent the {item} to {a} in this delivery.'
        else:
            correct = f'In that shipment, {b} received the {item} that {a} sent.'
            incorrect = f'In that shipment, {a} received the {item} that {b} sent.'
    elif family == 'hiring':
        source = f'In the sole hiring event described, {a} hired {b} to repair a {item}.'
        correct = f'{b} was hired by {a} for that repair.'
        incorrect = f'{a} was hired by {b} for that repair.'
    elif family == 'teaching':
        source = f'In this lesson, {a} was the only teacher and {b} was the only student. The lesson concerned repairing a {item}.'
        correct = f'In that lesson, {a} taught {b}.'
        incorrect = f'In that lesson, {b} taught {a}.'
    else:
        raise ValueError('Unknown role family')
    neutral = f'The {item} described was red.'
    return source, [(correct,'entailment'),(incorrect,'contradiction'),(neutral,'neutral')]


def make_roles(split, count_per_family, seed):
    names = {'train': TRAIN_NAMES, 'validation': VALIDATION_NAMES, 'challenge': CHALLENGE_NAMES}[split]
    families = ('hiring','teaching') if split == 'challenge' else ('sale','loan','gift','shipment')
    pairs = list(itertools.permutations(names, 2)); random.Random(seed).shuffle(pairs)
    if count_per_family > len(pairs):
        raise ValueError('Requested too many unique participant pairs.')
    rows = []
    for family in families:
        for index, (a,b) in enumerate(pairs[:count_per_family]):
            source, examples = role_triplet(family,a,b,ITEMS[index % len(ITEMS)],validation=split=='validation')
            for response,label in examples:
                rows.append({'group':f'synthetic-role-{split}-{family}-{index}', 'context':source,'response':response,
                             'nli_label':label,'source':'synthetic role-reversal templates v1',
                             'role_family':family,'template_partition':split,'human_reviewed':False})
    random.Random(seed+1).shuffle(rows)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base',type=Path,default=ROOT/'training_data/anli_r1')
    parser.add_argument('--output',type=Path,default=ROOT/'training_data/anli_roles_v1')
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        parser.error('Output is not empty. Choose a new folder; existing data will not be overwritten.')
    base = {name:read_examples(args.base/f'{name}.jsonl') for name in ('train','validation','test')}
    role_train=make_roles('train',20,42);role_validation=make_roles('validation',6,43);challenge=make_roles('challenge',8,44)
    merged={'train':base['train']+role_train,'validation':base['validation']+role_validation,'test':base['test']}
    audit=audit_splits({**merged,'role_challenge':challenge})
    args.output.mkdir(parents=True,exist_ok=True)
    outputs={**merged,'roles_train':role_train,'roles_validation':role_validation,'roles_challenge':challenge}
    for name,rows in outputs.items():
        # Preserve the reserved ANLI test bytes exactly.
        if name=='test':
            (args.output/'test.jsonl').write_bytes((args.base/'test.jsonl').read_bytes())
            continue
        text='\n'.join(json.dumps(row) for row in rows)+'\n'
        (args.output/f'{name}.jsonl').write_text(text,encoding='utf-8')
    manifest={'base':str(args.base),'audit':audit,'synthetic_train_pairs':len(role_train),'synthetic_validation_pairs':len(role_validation),
              'challenge_pairs':len(challenge),'human_reviewed':False,
              'test_unchanged_sha256':hashlib.sha256((args.base/'test.jsonl').read_bytes()).hexdigest(),
              'purpose':'Targeted diagnostic training experiment, not evidence of better real-world accuracy.',
              'split_design':'Different names and source/claim wording for train vs validation. Hiring/teaching held out as challenge families.',
              'review_required':'Inspect label correctness and linguistic shortcuts before a serious training run. Keep fresh lecture tests separate.'}
    (args.output/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print(json.dumps(audit,indent=2));print(f'Ready for review: {args.output}')


if __name__=='__main__':main()
