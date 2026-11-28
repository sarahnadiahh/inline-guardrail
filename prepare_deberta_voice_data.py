"""Draft active/passive relationship examples; human template review required."""
import csv
import json
from pathlib import Path

from train_nli import LABELS, audit_splits, read_examples, text_key

ROOT = Path(__file__).resolve().parent
NAMES = [('Adrian','Beatrice'),('Carmen','Dorian'),('Elise','Fabian'),('Giselle','Henrik'),
         ('Ines','Jasper'),('Beatrice','Carmen'),('Dorian','Elise'),('Fabian','Giselle')]
ITEMS = ['microscope','keyboard','rucksack','printer','compass','synthesizer','tripod','scanner']
PRICES = [('24','twenty-four'),('72','seventy-two'),('135','one hundred thirty-five')]


def templates(family,a,b,item,digits,words):
    if family=='sale':
        return [
            (f'{a} sold a {item} to {b} for {digits} dollars.',
             f'The {item} was bought by {b} from {a} for {words} dollars.',
             f'In that sale, the {item} was bought by {a} from {b}.',
             f'The {item} was paid for using a credit card.'),
            (f'The {item} was purchased by {b} from {a} for {words} dollars.',
             f'{a} sold the {item} to {b} for {digits} dollars.',
             f'In that purchase, {b} sold the {item} to {a}.',
             f'The {item} was paid for using a credit card.'),
            (f'{a} sold their {item} to {b} for {words} dollars.',
             f'The {item} was purchased by {b} from {a} for {digits} dollars.',
             f'In that sale, the {item} was purchased by {a} from {b}.',
             f'The {item} was paid for using a credit card.')]
    if family=='loan':
        return [
            (f'{a} lent a {item} to {b} for a week.',
             f'The {item} was borrowed by {b} from {a} for seven days.',
             f'In that loan, the {item} was borrowed by {a} from {b}.',
             f'A refundable deposit was required for the {item}.'),
            (f'The {item} was borrowed by {b} from {a} for seven days.',
             f'{a} lent the {item} to {b} for one week.',
             f'In that loan, {b} lent the {item} to {a}.',
             f'A refundable deposit was required for the {item}.'),
            (f'For the loan of this {item}, {a} was the lender and {b} was the borrower.',
             f'The {item} was loaned to {b} by {a}.',
             f'In that loan, the {item} was loaned to {a} by {b}.',
             f'A refundable deposit was required for the {item}.')]
    if family=='gift':
        return [
            (f'{a} gave a {item} to {b} as a gift, and {b} accepted it.',
             f'The {item} was received by {b} as a gift from {a}.',
             f'In that gift exchange, the {item} was given by {b} to {a} instead.',
             f'The {item} was wrapped in blue paper.'),
            (f'The {item} was received by {b} as a gift from {a}.',
             f'{a} gave the {item} to {b} as a gift.',
             f'In that gift exchange, {a} received the {item} from {b} instead.',
             f'The {item} was wrapped in blue paper.'),
            (f'This gift consisted of a {item}. The donor was {a} and the recipient was {b}.',
             f'The {item} was given to {b} by {a}.',
             f'In that gift exchange, the donor of the {item} was {b} instead of {a}.',
             f'The {item} was wrapped in blue paper.')]
    if family=='delivery':
        return [
            (f'{a} sent a {item} to {b}. The shipment arrived and {b} received it.',
             f'The {item} was sent by {a} and received by {b}.',
             f'In that shipment, {b} sent the {item} to {a} instead.',
             f'The {item} was delivered on a Friday.'),
            (f'The {item} was delivered to {b} after being sent by {a}.',
             f'{b} received the {item} that {a} sent.',
             f'In that delivery, the {item} was sent by {b} to {a} instead.',
             f'The {item} was delivered on a Friday.'),
            (f'The shipment of this {item} arrived. Its sender was {a} and its recipient was {b}.',
             f'The {item} was received by {b} from {a}.',
             f'In that shipment, the recipient of the {item} was {a} instead of {b}.',
             f'The {item} was delivered on a Friday.')]
    raise ValueError('Unknown family')


def generate():
    rows = []
    for family in ('sale','loan','gift','delivery'):
        for i,((a,b),item) in enumerate(zip(NAMES,ITEMS)):
            digits,words = PRICES[i%len(PRICES)]
            for variant,(context,positive,negative,unknown) in enumerate(templates(family,a,b,item,digits,words)):
                for claim,label in [(positive,'entailment'),(negative,'contradiction'),(unknown,'neutral')]:
                    rows.append({'id':f'voice-{family}-{i}-{variant}-{label}',
                        'template_key':f'{family}-{variant}-{label}', 'group':f'voice-train-{family}-{i}',
                        'role_family':family,'template_variant':variant,'context':context,'response':claim,
                        'nli_label':label,'human_reviewed':False,'source':'Synthetic active/passive training draft',
                        'assumption':'Claims describe the same transaction, loan, gift or shipment as the context.'})
    return rows


def main():
    out = ROOT/'training_data/deberta_voice_training_draft'
    if out.exists() and any(out.iterdir()):
        raise ValueError('Preserve existing worksheet edits')
    rows = generate()
    source = ROOT/'training_data/deberta_paraphrase_mix_v2'
    splits = {'train':read_examples(source/'train.jsonl')+rows,
              **{s:read_examples(source/f'{s}.jsonl') for s in ('validation','test')},
              'paraphrase_validation':read_examples(source/'expanded_paraphrase_validation.jsonl')}
    audit_splits(splits)
    held = {text_key(r[k]) for s in ('validation','test','paraphrase_validation')
            for r in splits[s] for k in ('context','response')}
    assert not held & {text_key(r[k]) for r in rows for k in ('context','response')}
    out.mkdir(parents=True,exist_ok=True)
    (out/'additional_train_draft.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows),encoding='utf-8')
    examples = {}
    for row in rows:
        examples.setdefault(row['template_key'],row)
    fields = ['template_key','role_family','context','response','nli_label','human_reviewed','review_notes']
    with (out/'template_review.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=fields); writer.writeheader()
        for key,row in sorted(examples.items()):
            writer.writerow({k:row.get(k,'') for k in fields})
    (out/'manifest.json').write_text(json.dumps({'draft_examples':len(rows),'representative_templates':len(examples),
        'status':'Draft, not a training-ready mixture. Human template review pending; no training or deployment.',
        'coverage':'Four relationship families; active-to-passive, passive-to-active and role-noun phrasing; numbers in digits/words.',
        'limitations':'Templates remain synthetic. Representative review does not review every substitution or prove generalization. Claims refer to the same event. Held-out scenarios are kept separate, but syntax intentionally overlaps the targeted skill.'},indent=2),encoding='utf-8')
    print(f'Prepared {len(rows)} draft training pairs and {len(examples)} representative reviews. No exact sentence overlap with held-out splits.',flush=True)


if __name__=='__main__':
    main()
