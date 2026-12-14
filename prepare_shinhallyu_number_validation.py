"""Prepare unscored document-separated numeric validation from OCR drafts."""
import csv
import json
from collections import Counter
from pathlib import Path

from compare_hard_meaning_pilot import sha

ROOT=Path(__file__).resolve().parent
OCR=ROOT/'training_data/shinhallyu_ocr_v1'
OUT=ROOT/'training_data/shinhallyu_number_validation_draft_v1'
GROUPS=[
 (5,'committee_and_policy_dates',[
  ('entailment','The Hallyu Cooperation Committee was launched in February 2020, and the promotion policy plan was announced in July of that year.'),
  ('contradiction','The Hallyu Cooperation Committee was launched in July 2020, and the promotion policy plan was announced in February of that year.'),
  ('neutral','The Hallyu Cooperation Committee held its first meeting on February 13, 2020.')]),
 (5,'organization_counts',[
  ('entailment','The Hallyu Cooperation Committee involved thirteen ministries and twelve public institutions.'),
  ('contradiction','The Hallyu Cooperation Committee involved twelve ministries and thirteen public institutions.'),
  ('neutral','Each of the thirteen ministries sent twelve representatives to the committee.')]),
 (6,'budget_item_amounts',[
  ('entailment','The listed allocation for Hallyu Cultural Festivals was 9.2 billion KRW, compared with 5 billion KRW for K-Brand Hallyu Marketing.'),
  ('contradiction','The listed allocation for Hallyu Cultural Festivals was 5 billion KRW, compared with 9.2 billion KRW for K-Brand Hallyu Marketing.'),
  ('neutral','The 9.2 billion KRW festival allocation was divided equally among five cities.')]),
 (13,'show_viewership_bindings',[
  ('entailment','The slide reports 111 million households in 17 days for Squid Game, versus 82 million households in 28 days for Bridgerton Season 1.'),
  ('contradiction','The slide reports 82 million households in 28 days for Squid Game, versus 111 million households in 17 days for Bridgerton Season 1.'),
  ('neutral','Of the 111 million households that watched Squid Game, 17 million were in Korea.')]),
 (15,'song_release_dates',[
  ('entailment','Dynamite was released on August 21, 2020, whereas Butter was released on May 21, 2021.'),
  ('contradiction','Butter was released on August 21, 2020, whereas Dynamite was released on May 21, 2021.'),
  ('neutral','Dynamite was recorded on August 21, 2020, whereas Butter was recorded on May 21, 2021.')]),
 (16,'speech_year_bindings',[
  ('entailment','BTS delivered its Love Yourself campaign speech at the UN General Assembly in 2018 and its UN SDG Moment messages in 2021.'),
  ('contradiction','BTS delivered its Love Yourself campaign speech at the UN General Assembly in 2021 and its UN SDG Moment messages in 2018.'),
  ('neutral','The BTS Love Yourself campaign speech at the UN General Assembly in 2018 lasted twenty-one minutes.')]),
]


def main():
    if OUT.exists():raise ValueError('Preserve the existing draft and review.')
    pages={r['page']:r for r in json.loads((OCR/'pages.json').read_text(encoding='utf-8'))}
    metadata=json.loads((OCR/'manifest.json').read_text(encoding='utf-8'))
    # These page images were inspected by the assistant before drafting labels.
    # This does not replace the user's extraction/label review.
    starts={5:'New Hallyu (Hallyu 4.0) Policies',6:'New Hallyu (Hallyu 4.0) Policies',
            13:'Netflix Original Series Squid Game',15:'BTS: A Representative Case',16:'BTS: A Representative Case'}
    rows=[]
    for page,family,claims in GROUPS:
        text=pages[page]['text'];context=text[text.index(starts[page]):]
        for label,claim in claims:
            rows.append(dict(id=f'shinhallyu-number-{len(rows)+1:03}',group='document-shinhallyu-validation',
                filename=metadata['filename'],page=page,binding_family=family,context=context,response=claim,
                suggested_nli_label=label,nli_label=label,human_reviewed=False,extraction_ok='',review_decision='',notes='',
                source_sha256=metadata['sha256'],extraction_method='Windows OCR en-US; not native PDF text',
                assistant_visual_check='selected page image inspected; user confirmation pending',
                purpose='development validation only; never training'))
    training_paths=[ROOT/'training_data/music_lecture_training_draft_v1/reviewed.jsonl',
                    ROOT/'training_data/event_number_training_draft_v1/reviewed.jsonl']
    for path in training_paths:
        train=[json.loads(s) for s in path.read_text(encoding='utf-8').splitlines()]
        for field in ('filename','source_sha256','group','context'):
            if {r[field] for r in train}&{r[field] for r in rows}:raise ValueError(f'Training overlap: {field}')
    assert len(rows)==18 and len({(r['context'],r['response']) for r in rows})==18
    OUT.mkdir(parents=True)
    (OUT/'draft.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf-8')
    with (OUT/'review.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    (OUT/'manifest.json').write_text(json.dumps(dict(examples=18,labels=dict(Counter(r['nli_label'] for r in rows)),
        unique_pages=sorted({r['page'] for r in rows}),ocr_sha256=sha(OCR/'pages.json'),source_sha256=metadata['sha256'],
        training_file_sha256={str(p.relative_to(ROOT)):sha(p) for p in training_paths},
        partition='development validation; supersedes earlier unused Shinhallyu training proposal before any training or scoring on this document',
        limitations='One document, assistant-drafted cases, matched label triplets and related error categories. Not an independent final test. OCR has errors elsewhere; user must confirm exact numbers and context on selected pages. Evaluate source-grounded support, not external historical truth. No model predictions, training, or reserved Democratization access.'),indent=2),encoding='utf-8')
    (OUT/'REVIEW.txt').write_text(
        'Review all 18 rows against physical PDF pages 5, 6, 13, 15, 16.\n'
        'OCR text is a draft. Verify numbers, units, dates, headings, and which event each belongs to.\n'
        'Set extraction_ok=TRUE only after checking the PDF image. Check nli_label, then set human_reviewed=TRUE.\n'
        'entailment=supported whole claim; contradiction=conflicts with context; neutral=not established.\n'
        'Use review_decision=change/exclude and notes for errors or ambiguity. Do not correct labels based on model predictions.\n'
        'This whole Shinhallyu document is now designated validation only, replacing its unused training proposal. It must not enter training.\n'
        'Images are available in training_data/shinhallyu_ocr_v1/images. No model scoring or training has occurred.\n',encoding='utf-8')
    print('Prepared 18 document-separated OCR validation candidates:',OUT/'review.csv')


if __name__=='__main__':main()
