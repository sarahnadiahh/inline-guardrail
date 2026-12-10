"""Prepare reviewed-source/identity distinction examples; never train or score."""
import csv
import hashlib
import json
from pathlib import Path

from train_nli import text_key

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'training_data/source_identity_training_draft'

GROUPS=[
 ('fictional_support_profile',
  'The help-desk training profile is a fictional composite created from records of actual support calls. It combines experiences from several callers and does not depict any one actual caller.',
  [('entailment','Records of actual support calls were used to create the fictional training profile.'),
   ('entailment','The profile combines experiences from multiple callers rather than depicting one actual caller.'),
   ('contradiction','The training profile depicts one actual caller rather than a fictional composite.'),
   ('contradiction','The fictional profile was created without using records of actual support calls.'),
   ('neutral','The fictional caller is named Elena and is 42 years old.'),
   ('neutral','The profile was created for an advanced technical-support course.')]),
 ('identity_not_established',
  'The sales-workshop profile is based on actual customer interviews. It describes common purchasing needs.',
  [('entailment','Actual customer interviews inform the sales-workshop profile.'),
   ('entailment','The profile describes purchasing needs shared by customers.'),
   ('contradiction','The sales-workshop profile is not based on actual customer interviews.'),
   ('contradiction','The profile describes no purchasing needs.'),
   ('neutral','The workshop profile depicts one actual customer.'),
   ('neutral','The workshop profile is a fictional composite rather than one actual customer.')]),
 ('actual_participant',
  'The witness account documents one actual participant, Lena, interviewed in June. It is not an invented character or a composite of multiple participants.',
  [('entailment','The account concerns an actual participant rather than an invented character.'),
   ('entailment','Lena was interviewed in June.'),
   ('contradiction','The account describes a fictional composite rather than an actual participant.'),
   ('contradiction','Lena was interviewed in December instead of June.'),
   ('neutral','Lena has the surname Harper.'),
   ('neutral','Lena was the oldest participant in the study.')]),
 ('simulation_vs_observed_event',
  'The harbour evacuation exercise is a computer simulation informed by observations from real drills. Its emergency scenario is invented, not a replay of an actual incident.',
  [('entailment','Observations from real drills informed the computer simulation.'),
   ('entailment','The emergency scenario is invented rather than a replay of an actual incident.'),
   ('contradiction','The emergency scenario replays an actual incident rather than an invented event.'),
   ('contradiction','The computer simulation was developed without observations from real drills.'),
   ('neutral','The simulated emergency involves a warehouse fire.'),
   ('neutral','The simulation assumes a wind speed of twenty kilometres per hour.')]),
 ('replica_of_specific_object',
  'The digital replica represents the specific physical pump P-17 installed in a water treatment plant. Its dimensions were measured directly from that pump, rather than averaged across several pumps.',
  [('entailment','The digital replica represents a specific physical pump that is installed in a water treatment plant.'),
   ('entailment','The replica dimensions come from direct measurements of pump P-17.'),
   ('contradiction','The replica dimensions were averaged across several pumps rather than measured from P-17.'),
   ('contradiction','The digital replica represents no specific physical pump.'),
   ('neutral','Pump P-17 was installed in 2021.'),
   ('neutral','Pump P-17 was manufactured in Japan.')]),
 ('anonymised_real_interview',
  'The report contains an anonymised transcript of a real interview with one nurse. Names were replaced for privacy, but the answers were not fabricated and no other interviews were combined.',
  [('entailment','The anonymised transcript comes from an actual interview with one nurse.'),
   ('entailment','The report replaces names to protect privacy.'),
   ('contradiction','The report contains fabricated answers from a fictional interview.'),
   ('contradiction','The transcript combines answers from several different interviews.'),
   ('neutral','The interviewed nurse is the head of a hospital ward.'),
   ('neutral','The interviewed nurse is forty years old.')]),
]


def main():
    if OUT.exists() and any(OUT.iterdir()):raise ValueError('Preserve existing draft/reviews.')
    rows=[]
    for group,context,claims in GROUPS:
        for label,response in claims:
            rows.append({'id':f'source-identity-{len(rows)+1:03}','group':'source-identity-training-'+group,
                'context':context,'response':response,'suggested_nli_label':label,'nli_label':label,
                'human_reviewed':False,'review_decision':'','notes':'',
                'source':'Assistant-authored contrastive training draft; no external document',
                'purpose':'training-only candidate; not merged, scored or trained'})
    keys={(text_key(r['context']),text_key(r['response'])) for r in rows}
    if len(keys)!=len(rows):raise ValueError('Duplicate pair')
    contexts={text_key(r['context']) for r in rows}
    reserved=[ROOT/'evaluation/meaning_controls_v1/reviewed.jsonl',
              ROOT/'evaluation/frozen_challenge_v1/cases.jsonl',
              ROOT/'evaluation/tchaikovsky_holdout_v1/reviewed.jsonl',
              ROOT/'training_data/lecture_domain_mix_v1/validation.jsonl',
              ROOT/'training_data/lecture_domain_mix_v1/paraphrase_validation.jsonl']
    checked=[]
    for path in reserved:
        if not path.exists():raise ValueError(f'Reserved dataset missing: {path.name}')
        for line in path.read_text(encoding='utf-8-sig').splitlines():
            if not line.strip():continue
            row=json.loads(line)
            if text_key(row['context']) in contexts:raise ValueError('Reserved context overlap')
            if (text_key(row['context']),text_key(row['response'])) in keys:raise ValueError('Reserved pair overlap')
        checked.append({'path':str(path.relative_to(ROOT)),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'review.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    (OUT/'draft.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows),encoding='utf-8')
    manifest={'examples':len(rows),'context_groups':len(GROUPS),'labels':{'entailment':12,'contradiction':12,'neutral':12},
        'status':'Unreviewed assistant-authored training candidate. No predictions/training or model changes.',
        'reserved_overlap_checks':checked,'limitations':'Exact context/pair separation only. Concepts were deliberately chosen from observed diagnostic failures, so semantic/template independence is not established. Synthetic examples alone do not demonstrate generalization. Some contexts explicitly establish identity and others do not.',
        'next':'Review every pair, then freeze approved data. Prepare separate source-disjoint validation for this distinction before selecting a new checkpoint. Keep all existing diagnostic cases out of training.'}
    (OUT/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print(f'Prepared {len(rows)} draft training pairs across {len(GROUPS)} contexts. Reserved exact-context checks passed. No model run.')


if __name__=='__main__':main()
