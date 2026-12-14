"""Prepare training-only context contrasts: identical claims, changing evidence."""
import csv
import hashlib
import json
from pathlib import Path
from train_nli import text_key,read_examples

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'training_data/context_contrast_training_draft_v1'
CONTRASTS=[
 ('header_absence','Equipment walkthrough is listed as an inspection without operators.',[
   ('entailment','Inspection modes\nOperators present:\n- Calibration review\nOperators absent:\n- Equipment walkthrough'),
   ('contradiction','Inspection modes\nOperators present:\n- Equipment walkthrough\nOperators absent:\n- Calibration review'),
   ('neutral','Available inspections:\n- Equipment walkthrough\n- Calibration review\nThe operator-attendance requirements are not specified.')]),
 ('header_presence','A rehearsal interview is listed as a method involving volunteers.',[
   ('entailment','Workshop methods\nVolunteer-free:\n- Expert assessment\nWith volunteers:\n- Rehearsal interview'),
   ('contradiction','Workshop methods\nVolunteer-free:\n- Rehearsal interview\nWith volunteers:\n- Expert assessment'),
   ('neutral','Workshop methods include expert assessment and rehearsal interviews. No information about volunteer involvement is provided.')]),
 ('causal_direction','A power outage triggered the cold-storage alarm.',[
   ('entailment','The cold-storage alarm started because the electricity supply failed. The outage caused the alarm to activate.'),
   ('contradiction','The cold-storage alarm was already sounding before electricity was lost. The power outage did not trigger the alarm.'),
   ('neutral','An alarm sounded in cold storage, and a power outage was recorded that evening. Their order and causal relationship were not recorded.')]),
 ('transfer_roles','Leila handed the access card to Marco.',[
   ('entailment','Marco received the access card from Leila when she handed it to him.'),
   ('contradiction','Marco handed the access card to Leila. There was no transfer of the card from Leila to Marco.'),
   ('neutral','Leila and Marco were issued access credentials for the building. No card transfer between them was documented.')]),
 ('numerical_paraphrase','A panel of three to five reviewers detects roughly seventy percent of the issues.',[
   ('entailment','Review-panel guidance: 3–5 reviewers typically identify approximately 70% of the issues.'),
   ('contradiction','For a panel of 3–5 reviewers, the stated detection rate is roughly 20%, not roughly 70% of the issues.'),
   ('neutral','The review procedure uses panels of 3–5 reviewers. The proportion of issues they detect is not reported.')]),
 ('scope','Every participant must submit a written report.',[
   ('entailment','Each participant is required to submit a written report. There are no exceptions to this requirement.'),
   ('contradiction','Participants are not required to submit written reports; only a group oral presentation is required.'),
   ('neutral','Participants prepare short oral presentations. The instructions give no information about written reports.')]),
 ('possibility_vs_confirmation','The observatory will be open to visitors on Friday.',[
   ('entailment','The observatory has confirmed that visitors will be admitted on Friday.'),
   ('contradiction','The observatory will remain closed to visitors throughout Friday.'),
   ('neutral','Opening the observatory to visitors on Friday is under consideration. No decision has been made.')]),
 ('real_source_vs_identity','The character Mara is a real interview participant.',[
   ('entailment','Mara is the pseudonym of one actual participant interviewed for the study. The character represents that person rather than an invented composite.'),
   ('contradiction','Mara is an invented composite character, not a real interview participant.'),
   ('neutral','The workshop character Mara was developed using real interview records. The materials do not establish whether Mara represents a real individual or an invented composite.')]),
]


def main():
    if OUT.exists():raise ValueError('Preserve the existing draft and user review.')
    protected=[ROOT/'training_data/hard_meaning_mix_v1'/f for f in ['train.jsonl','validation.jsonl','paraphrase_validation.jsonl','test.jsonl']]
    protected+=[ROOT/'evaluation/meaning_controls_v1/reviewed.jsonl',ROOT/'heldout_test.jsonl']
    old_contexts=set();old_claims=set();hashes={}
    for path in protected:
        hashes[str(path.relative_to(ROOT))]=hashlib.sha256(path.read_bytes()).hexdigest()
        for line in path.read_text(encoding='utf-8-sig').splitlines():
            if not line.strip():continue
            row=json.loads(line)
            old_contexts.add(text_key(row.get('context',row.get('evidence'))))
            old_claims.add(text_key(row.get('response',row.get('claim'))))
    rows=[]
    for family,claim,contexts in CONTRASTS:
        if text_key(claim) in old_claims:raise ValueError('Existing protected claim reused.')
        for label,context in contexts:
            if text_key(context) in old_contexts:raise ValueError('Existing protected context reused.')
            rows.append({'id':f'context-contrast-{len(rows)+1:03}',
                'group':'context-contrast-training-'+family,'contrast_id':family,
                'context':context,'response':claim,'suggested_nli_label':label,
                'nli_label':label,'human_reviewed':False,'review_decision':'','notes':'',
                'source':'Assistant-authored synthetic context-contrast draft; not a source quotation',
                'purpose':'training-only candidate; never independent evaluation'})
    # Validate the central construction without treating related contexts as independent groups.
    for family,_,_ in CONTRASTS:
        group=[r for r in rows if r['contrast_id']==family]
        if len({r['response'] for r in group})!=1 or {r['nli_label'] for r in group}!={'entailment','contradiction','neutral'}:
            raise ValueError('Each contrast must keep the claim fixed across all three labels.')
    OUT.mkdir(parents=True)
    draft=OUT/'draft.jsonl'
    draft.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf-8')
    read_examples(draft)
    with (OUT/'review.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    (OUT/'manifest.json').write_text(json.dumps({'examples':len(rows),'contrast_groups':len(CONTRASTS),
        'labels':{'entailment':8,'contradiction':8,'neutral':8},'protected_file_sha256':hashes,
        'note':'The exact same claim has different labels across three distinct contexts. All three variants must stay in the same training group. No exact protected context or claim reuse; known error categories overlap intentionally. Labels are assistant suggestions pending human confirmation. No validation cases, trained weights or deployment changes.'},indent=2),encoding='utf-8')
    (OUT/'REVIEW.txt').write_text(
        'Review three consecutive rows as a set: the CLAIM is identical; only the CONTEXT changes.\n'
        'entailment: this context supports the entire claim.\n'
        'contradiction: this context conflicts with the claim.\n'
        'neutral: this context does not establish whether the claim is true.\n'
        'Check each prefilled nli_label. Mark human_reviewed TRUE only after checking.\n'
        'Use review_decision=exclude with notes for ambiguity. Do not use PASS to mark review completion.\n'
        'These are invented scenarios and training candidates, not historical facts or a final test.\n',encoding='utf-8')
    print('Prepared 24 candidates in 8 same-claim contrast groups:',OUT/'review.csv')


if __name__=='__main__':main()
