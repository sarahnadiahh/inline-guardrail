"""Broaden role-training syntax; keep v1 validation and reserved tests unchanged."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import random

from prepare_role_data import TRAIN_NAMES, ITEMS, role_triplet
from train_nli import read_examples, audit_splits

ROOT = Path(__file__).resolve().parent


def variants(family, a, b, item):
    source, examples = role_triplet(family, a, b, item)
    result = [(source, examples[0][0], examples[1][0])]
    if family == 'sale':
        result += [
            (f'A {item} was purchased by {b} from {a} in the only purchase described.',
             f'{a} sold the {item} to {b} in that purchase.', f'{b} sold the {item} to {a} in that purchase.'),
            (f'During one purchase of a {item}, {b} was the buyer and {a} was the seller.',
             f'The {item} was bought by {b} from {a}.', f'The {item} was bought by {a} from {b}.'),
            (f'In this transaction, {b} paid {a} for a {item} that {a} sold to {b}.',
             f'The buyer in this transaction was {b}.', f'The buyer in this transaction was {a}.')]
    elif family == 'loan':
        result += [
            (f'A {item} was borrowed by {b} from {a} for one week in the only loan described.',
             f'{a} lent the {item} to {b} for that loan.', f'{b} lent the {item} to {a} for that loan.'),
            (f'{a} acted as lender of a {item}; {b} acted as borrower. No other lender or borrower participated in this loan.',
             f'The {item} was borrowed by {b} from {a}.', f'The {item} was borrowed by {a} from {b}.'),
            (f'{a} loaned a {item} to {b}; {b} took the item on loan for a week. This was the sole loan described.',
             f'The {item} was loaned by {a} to {b}.', f'The {item} was loaned by {b} to {a}.')]
    elif family == 'gift':
        result += [
            (f'A {item} was received as a gift by {b} from {a}. This was a single one-way gift.',
             f'{a} gave the {item} to {b}.', f'{b} gave the {item} to {a}.'),
            (f'The donor of this {item} was {a}; the recipient was {b}. This was a single one-way gift.',
             f'{b} received the {item} from {a}.', f'{a} received the {item} from {b}.'),
            (f'{a} presented {b} with a {item} as a gift; {b} accepted the gift. Only this one-way gift is described.',
             f'The {item} was given to {b} by {a}.', f'The {item} was given to {a} by {b}.')]
    elif family == 'shipment':
        result += [
            (f'A {item} was delivered to {b} after being sent by {a} in a single shipment.',
             f'{b} received the {item} sent by {a}.', f'{a} received the {item} sent by {b}.'),
            (f'For this delivery of a {item}, {a} was the sender and {b} was the addressee. The shipment arrived.',
             f'The {item} was sent by {a} to {b}.', f'The {item} was sent by {b} to {a}.'),
            (f'{a} dispatched a {item} addressed to {b}; the parcel reached {b}. There was just one shipment.',
             f'The recipient of this shipment was {b}.', f'The recipient of this shipment was {a}.')]
    else:
        raise ValueError('Unknown role family')
    return result


def training_rows(count=12, seed=42):
    pairs = list(itertools.permutations(TRAIN_NAMES, 2)); random.Random(seed).shuffle(pairs)
    rows = []
    for family in ('sale','loan','gift','shipment'):
        for index, (a,b) in enumerate(pairs[:count]):
            item = ITEMS[index % len(ITEMS)]
            for version, (source, correct, incorrect) in enumerate(variants(family,a,b,item)):
                for response,label in [(correct,'entailment'),(incorrect,'contradiction'),(f'The {item} described was red.','neutral')]:
                    rows.append({'group':f'role-v2-train-{family}-{index}', 'context':source,'response':response,
                                 'nli_label':label,'role_family':family,'template_variant':version,
                                 'source':'synthetic role syntax expansion v2','human_reviewed':False})
    random.Random(seed+1).shuffle(rows)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'training_data/anli_roles_v2')
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        parser.error('Output folder is not empty; choose a new output path.')
    original = ROOT/'training_data/anli_r1'; previous = ROOT/'training_data/anli_roles_v1'
    added = training_rows()
    data = {'train':read_examples(original/'train.jsonl')+added,
            'validation':read_examples(previous/'validation.jsonl'), 'test':read_examples(previous/'test.jsonl'),
            'role_challenge':read_examples(previous/'roles_challenge.jsonl')}
    audit = audit_splits(data)
    args.output.mkdir(parents=True,exist_ok=True)
    for name,rows in [('train',data['train']),('roles_train',added)]:
        (args.output/f'{name}.jsonl').write_text('\n'.join(json.dumps(r) for r in rows)+'\n',encoding='utf-8')
    hashes = {}
    for name in ('validation','test','roles_validation','roles_challenge'):
        content = (previous/f'{name}.jsonl').read_bytes()
        (args.output/f'{name}.jsonl').write_bytes(content)
        hashes[name] = hashlib.sha256(content).hexdigest()
    (args.output/'manifest.json').write_text(json.dumps({'audit':audit,'synthetic_pairs':len(added),
         'template_variants_per_family':4,'human_reviewed':False,'unchanged_v1_split_hashes':hashes,
         'purpose':'Address active/passive and role-noun wording gaps found using development data.',
         'caution':'Validation has been inspected and is development data, not an unbiased final test. No accuracy gain is established.'},indent=2),encoding='utf-8')
    print(json.dumps(audit,indent=2));print(f'Prepared for review, not trained: {args.output}')


if __name__=='__main__':main()
