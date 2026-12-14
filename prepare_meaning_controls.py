"""Prepare interpretation-only diagnostics; no training or prediction calls."""
import csv
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'evaluation/meaning_controls_v1'

GROUPS=[
    ('research_vs_identity',
     'Personas must be derived from actual user research. One persona represents a group of users with similar needs.',
     [('entailment','A persona should be based on research involving actual users.'),
      ('contradiction','Personas must not be derived from actual user research.'),
      ('neutral','A persona must be a real individual rather than a synthesised profile.')]),
    ('fictional_case_vs_real_records',
     'The training case describes a fictional patient. It combines information from the medical records of several real patients.',
     [('entailment','The fictional training case uses information from real patient records.'),
      ('contradiction','The training case describes a real patient rather than a fictional patient.'),
      ('neutral','The fictional patient in the training case is 72 years old.')]),
    ('visit_vs_residence',
     'Aisha visited Paris in 2022.',
     [('entailment','Aisha travelled to Paris in 2022.'),
      ('contradiction','Aisha did not visit Paris at any time in 2022.'),
      ('neutral','Aisha currently lives in Paris.')]),
    ('possibility_vs_confirmation',
     'The team is considering launching the product in June, but no launch date has been confirmed.',
     [('entailment','June is being considered as a possible launch month.'),
      ('contradiction','The team has already confirmed a June launch date.'),
      ('neutral','The product will definitely launch in June.')]),
]


def main():
    if OUT.exists() and any(OUT.iterdir()):raise ValueError('Preserve existing review data.')
    OUT.mkdir(parents=True,exist_ok=True)
    rows=[]
    for group,context,claims in GROUPS:
        for label,claim in claims:
            rows.append({'id':f'meaning-{len(rows)+1:03}','group':group,'context':context,'response':claim,
                         'suggested_nli_label':label,'nli_label':label,'human_reviewed':False,
                         'review_decision':'','notes':''})
    with (OUT/'review.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    (OUT/'draft.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows),encoding='utf-8')
    manifest={'examples':len(rows),'groups':len(GROUPS),'labels':{'entailment':4,'contradiction':4,'neutral':4},
              'purpose':'Interpretation-only development diagnostic. Direct context/claim pairs bypass PDF extraction and retrieval.',
              'provenance':'Assistant-authored after inspecting known failures and mentor feedback. Research-vs-identity is based on the already observed persona error; visit/possibility examples follow previously discussed cases. Not an independent test or new source corpus.',
              'status':'Draft labels await review. No model predictions, training, deployment or Gemini calls.',
              'training_policy':'Do not merge into training. Later training examples must be separately sourced/reviewed; these remain diagnostics.'}
    (OUT/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print(f'Prepared {len(rows)} unscored draft interpretation controls: {OUT/"review.csv"}')


if __name__=='__main__':main()
