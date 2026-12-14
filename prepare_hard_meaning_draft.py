"""Prepare contrastive, synthetic training-only candidates for human review."""
import csv
import hashlib
import json
from pathlib import Path
from train_nli import text_key

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'training_data/hard_meaning_training_draft_v1'
GROUPS=[
 ('causal_direction',
  'Northbridge school closed on Monday because the boiler failed. The closure was a consequence of the failure; it did not cause the failure.',
  [('entailment','A boiler breakdown caused Northbridge school to close on Monday.'),
   ('contradiction','Closing the school caused the boiler to fail.'),
   ('neutral','The boiler failed because its annual inspection had been skipped.')]),
 ('real_sources_unknown_identity',
  'The transit-workshop persona draws on recorded interviews with real commuters. It describes recurring concerns about travelling to work.',
  [('entailment','Interviews with actual commuters informed the transit-workshop persona.'),
   ('contradiction','The transit-workshop persona was developed without using commuter interviews.'),
   ('neutral','The individual portrayed by the transit-workshop persona exists in real life.')]),
 ('simulation_and_measurements',
  'Weather exhibition\nDisplayed storm: an illustrative simulation, not a replay of an observed storm.\nMeasurements used: collected during real field campaigns.',
  [('entailment','Real field measurements were used in an illustrative storm simulation.'),
   ('contradiction','The displayed storm sequence replays an actual observed storm.'),
   ('neutral','The simulated storm reaches a maximum wind speed of 90 kilometres per hour.')]),
 ('documentary_sources_unknown_narrator',
  'A dramatised city-guide narrative for Eastbridge was based on genuine residents\' diaries. The guide describes typical daily routines but does not identify the narrator as any particular diarist.',
  [('entailment','Genuine diaries supplied material for the dramatised Eastbridge narrative.'),
   ('contradiction','The Eastbridge narrative was created without using genuine diaries.'),
   ('neutral','The narrator of the Eastbridge guide is one of the actual people who wrote those diaries.')]),
 ('numeric_paraphrase_in_list',
  'Review protocol\nRecommended team\n\u2022 2\u20134 analysts can typically detect approximately 60% of the defects.\n\u2022 This is an estimate, not a guarantee that every defect will be found.',
  [('entailment','A team of two to four analysts can usually identify about sixty percent of the defects.'),
   ('contradiction','Two to four analysts are guaranteed to find all of the defects.'),
   ('neutral','All defects missed by the analysts are cosmetic rather than functional.')]),
 ('bound_pronoun_and_paraphrase',
  'Elena was the site coordinator. Arun was the safety officer. After inspecting the damaged east gate, she closed that gate while Arun notified the repair team.',
  [('entailment','The site coordinator shut the damaged east gate after examining it.'),
   ('contradiction','Elena kept the damaged east gate open instead of closing it.'),
   ('neutral','The repair team replaced the east gate before sunset.')]),
 ('header_scope',
  'Assessment methods\nWithout participants:\n- Expert walkthrough\n- Standards inspection\nWith participants:\n- Task-based usability session',
  [('entailment','Expert walkthroughs and standards inspections are listed as methods without participants.'),
   ('contradiction','Standards inspection is listed as a method with participants.'),
   ('neutral','Expert walkthroughs discover more issues than task-based usability sessions.')]),
 ('instrumentation_unspecified',
  'The annual chamber-music showcase lists twelve ensembles. The programme does not specify which instruments each ensemble uses.',
  [('entailment','Twelve musical groups are listed in the chamber-music showcase programme.'),
   ('contradiction','No ensembles are listed in the chamber-music showcase programme.'),
   ('neutral','All twelve listed ensembles are string quartets.')]),
]


def main():
    if OUT.exists():raise ValueError('Preserve the existing review draft.')
    protected=[ROOT/'heldout_test.jsonl',ROOT/'evaluation/meaning_controls_v1/reviewed.jsonl',
        ROOT/'training_data/source_identity_training_draft/reviewed.jsonl',
        ROOT/'training_data/source_identity_validation_draft/reviewed.jsonl',
        ROOT/'training_data/lecture_domain_mix_v1/train.jsonl',
        ROOT/'training_data/lecture_domain_mix_v1/validation.jsonl',
        ROOT/'training_data/lecture_domain_mix_v1/paraphrase_validation.jsonl',
        ROOT/'training_data/lecture_domain_mix_v1/test.jsonl']
    contexts=set();pairs=set();hashes={}
    for path in protected:
        if not path.exists():raise ValueError(f'Missing protected data: {path}')
        hashes[str(path.relative_to(ROOT))]=hashlib.sha256(path.read_bytes()).hexdigest()
        for line in path.read_text(encoding='utf-8-sig').splitlines():
            if not line.strip():continue
            row=json.loads(line);context=row.get('context',row.get('evidence'));claim=row.get('response',row.get('claim'))
            contexts.add(text_key(context));pairs.add((text_key(context),text_key(claim)))
    rows=[]
    for family,context,claims in GROUPS:
        if text_key(context) in contexts:raise ValueError('Existing context reused')
        for label,claim in claims:
            if (text_key(context),text_key(claim)) in pairs:raise ValueError('Existing pair reused')
            rows.append({'id':f'hard-meaning-{len(rows)+1:03}','group':'hard-meaning-training-'+family,
                'category':family,'context':context,'response':claim,
                'suggested_nli_label':label,'nli_label':label,'human_reviewed':False,
                'review_decision':'','notes':'','source':'Assistant-authored synthetic training draft; not a PDF quotation',
                'purpose':'training candidate only; not merged or trained'})
    OUT.mkdir(parents=True)
    (OUT/'draft.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf-8')
    with (OUT/'review.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    (OUT/'manifest.json').write_text(json.dumps({'examples':len(rows),'groups':len(GROUPS),
        'protected_data_sha256':hashes,'exact_context_or_pair_overlap':False,
        'note':'Targets known failure categories, so semantic overlap is intentional. Exact separation does not imply independence. No model scores appear in the review CSV to reduce anchoring. Draft labels require human confirmation. Keep these examples training-only and obtain separate validation contexts before training.'},indent=2),encoding='utf-8')
    (OUT/'REVIEW.txt').write_text(
        'Review the 24 synthetic context/claim pairs. These are invented scenarios, not lecture facts.\n'
        'nli_label: entailment = fully supported; contradiction = conflicts with the context; neutral = not established either way.\n'
        'Do not use PASS as a review-completion marker. The human_reviewed column records completion (TRUE).\n'
        'Check every prefilled label. Correct nli_label if needed; record reasons in notes.\n'
        'If wording or pronoun binding is ambiguous, use review_decision=exclude and explain why.\n'
        'Do not add external knowledge. Preserve context and response until any edits can be recorded explicitly.\n'
        'This is a candidate training draft. No new model has been trained or activated.\n',encoding='utf-8')
    print('Prepared 24 examples (8 contexts; 8 examples per NLI label):',OUT/'review.csv')


if __name__=='__main__':main()
