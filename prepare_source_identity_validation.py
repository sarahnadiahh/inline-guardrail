"""Freeze reviewed training pairs; draft separate context-level validation."""
import csv
import hashlib
import json
from pathlib import Path

from train_nli import LABELS,audit_splits,read_examples

ROOT=Path(__file__).resolve().parent
TRAIN=ROOT/'training_data/source_identity_training_draft'
OUT=ROOT/'training_data/source_identity_validation_draft'

GROUPS=[
 ('fictional_legal_case',
  'The legal teaching case is fictional and combines details from several real court decisions. It does not describe any single actual court case.',
  [('entailment','Details from real court decisions were used in the fictional teaching case.'),
   ('contradiction','The teaching case describes one actual court case rather than a fictional combination.'),
   ('neutral','The defendant in the teaching case received a five-year sentence.')]),
 ('authentic_letters_unspecified_identity',
  'The exhibition sketch uses descriptions found in authentic letters. It illustrates typical clothing of the period.',
  [('entailment','Descriptions in authentic letters informed the exhibition sketch.'),
   ('contradiction','The exhibition sketch uses no descriptions from authentic letters.'),
   ('neutral','The person shown in the sketch is one verified historical individual.')]),
 ('actual_photograph',
  "The image is an unedited photograph of one actual lighthouse taken during a field visit. It is not an artist's reconstruction.",
  [('entailment','The image photographs an actual lighthouse rather than an imagined reconstruction.'),
   ('contradiction',"The image is an artist's reconstruction rather than a photograph of an actual lighthouse."),
   ('neutral','The lighthouse in the photograph is named North Point.')]),
 ('simulated_weather',
  'The rainfall animation is simulated using measured weather data. Its storm sequence is illustrative and does not reproduce an observed storm.',
  [('entailment','Measured weather data were used to create the simulated rainfall animation.'),
   ('contradiction','The animation reproduces an observed storm rather than an illustrative sequence.'),
   ('neutral','The animation represents rainfall on a Tuesday.')]),
 ('actor_vs_interview_participant',
  'The training video shows an actor performing a script based on interviews with real volunteers. The actor is playing a role, not appearing as one of the interviewed volunteers.',
  [('entailment','Interviews with real volunteers informed the script performed by the actor.'),
   ('contradiction','The actor appears as an interviewed volunteer rather than portraying a role.'),
   ('neutral','The actor has won a national acting award.')]),
 ('pseudonym_of_actual_respondent',
  'The survey narrative reproduces the answers of one real commuter identified by the pseudonym River. The pseudonym replaces a name; the narrative is not a combination of multiple respondents.',
  [('entailment','The narrative reports answers from an actual commuter using a substituted name.'),
   ('contradiction','The narrative combines several respondents into a fictional composite.'),
   ('neutral','River travels to work by train.')]),
]


def freeze_training():
    path=TRAIN/'review.csv'
    draft={r['id']:r for r in read_examples(TRAIN/'draft.jsonl')}
    with path.open(encoding='utf-8-sig',newline='') as f:
        reviews=[r for r in csv.DictReader(f) if r.get('id','').strip()]
    if len(reviews)!=36 or len({r['id'] for r in reviews})!=36 or {r['id'] for r in reviews}!=set(draft):
        raise ValueError('Expected every training draft exactly once')
    approved=[];changes=[]
    for review in reviews:
        if review['human_reviewed'].strip().lower()!='true':raise ValueError('Training review incomplete')
        decision=review.get('review_decision','').strip().lower()
        if decision not in ('','keep','change','exclude'):raise ValueError('Record comments in notes; unresolved review decision')
        if decision=='exclude':continue
        if review['nli_label'] not in LABELS:raise ValueError('Invalid NLI label')
        row={k:v for k,v in review.items() if k}
        row['human_reviewed']=True
        for key in ('context','response','nli_label','group'):
            if row[key]!=draft[row['id']][key]:changes.append({'id':row['id'],'field':key,'old':draft[row['id']][key],'new':row[key]})
        approved.append(row)
    content=''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in approved)
    frozen=TRAIN/'reviewed.jsonl'
    if frozen.exists() and frozen.read_text(encoding='utf-8')!=content:raise ValueError('Preserve previously frozen training examples')
    frozen.write_text(content,encoding='utf-8')
    confirmation={'approved':len(approved),'excluded':len(reviews)-len(approved),'changes':changes,
        'review_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'frozen_sha256':hashlib.sha256(frozen.read_bytes()).hexdigest(),
        'note':'User-confirmed review flags. Training candidate only; no mixture or weights changed.'}
    (TRAIN/'review_confirmation.json').write_text(json.dumps(confirmation,indent=2),encoding='utf-8')
    return approved


def main():
    if OUT.exists() and any(OUT.iterdir()):raise ValueError('Preserve existing validation draft/reviews')
    training=freeze_training()
    rows=[]
    for group,context,claims in GROUPS:
        for label,response in claims:
            rows.append({'id':f'identity-validation-{len(rows)+1:03}','group':'identity-validation-'+group,
                'context':context,'response':response,'suggested_nli_label':label,'nli_label':label,
                'human_reviewed':False,'review_decision':'','notes':'',
                'source':'Assistant-authored synthetic validation draft; no external document',
                'purpose':'validation only, never training'})
    reserved=read_examples(ROOT/'evaluation/meaning_controls_v1/reviewed.jsonl')
    audit=audit_splits({'new_training':training,'new_validation_draft':rows,'reserved_diagnostics':reserved})
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'review.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    (OUT/'draft.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows),encoding='utf-8')
    manifest={'audit':audit,'partition':'validation only','status':'Draft; labels require human review. No predictions, training or deployment.',
        'limitations':'Context/group separation, not independent real-document sampling. Concepts intentionally target observed failures and overlap semantically with training. Only six synthetic validation groups; use with general validation and existing guards, not as proof of real-world improvement.',
        'training_status':f'{len(training)} approved new training pairs frozen separately; not merged into any training run.'}
    (OUT/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print(f'Frozen {len(training)} reviewed training pairs; prepared {len(rows)} unscored validation drafts. Exact context/group audit passed.')


if __name__=='__main__':main()
