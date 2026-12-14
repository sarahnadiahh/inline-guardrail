"""Prepare document-separated Beethoven validation candidates for human review."""
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCES = ROOT/'training_data/new_lecture_sources_v1'
OUT = ROOT/'training_data/beethoven_validation_draft_v1'
GROUPS = [
 (1, "Beethoven's personality", 'complexity of his humanity.', 'qualified_description', [
  ('entailment', 'The description of Beethoven as harsh and impatient is presented as partly true but exaggerated.'),
  ('contradiction', 'The passage says that the harsh, impatient image fully captures the complexity of Beethoven\'s humanity.'),
  ('neutral', 'Beethoven\'s anger was caused by his hearing loss.')]),
 (1, 'Beethoven lived in a time', 'gentle and kind at times.', 'status_and_rights', [
  ('entailment', 'Beethoven insisted on equal rights when working for noblemen, even though he was their employee.'),
  ('contradiction', 'Beethoven accepted unequal rights when working for noblemen because he was their employee.'),
  ('neutral', 'Every nobleman who employed Beethoven agreed to his demand for equal rights.')]),
 (1, 'Although he seemed', 'many of his manuscript scores survive.', 'social_and_work_patterns', [
  ('entailment', 'Despite seeming solitary, Beethoven enjoyed socializing with friends.'),
  ('contradiction', 'Beethoven disliked socializing with friends.'),
  ('neutral', 'Beethoven met his friends every evening before composing.')]),
 (1, 'Although he seemed', 'many of his manuscript scores survive.', 'notebooks_and_cause', [
  ('entailment', 'The survival of many of Beethoven\'s manuscript scores is linked to his habit of recording ideas in composition notebooks.'),
  ('contradiction', 'Beethoven did not keep composition notebooks for recording ideas.'),
  ('neutral', 'Beethoven\'s composition notebooks were later donated to a museum by his nephew.')]),
 (2, "Journalism in Beethoven's time", 'strange and in bad taste”', 'reported_criticism', [
  ('entailment', 'The journalism excerpts describe Symphony No. 5 as a kind of unpleasant meowing.'),
  ('contradiction', 'The quoted description of Symphony No. 5 calls it pleasant rather than unpleasant meowing.'),
  ('neutral', 'The criticism of Symphony No. 5 was written by the same journalist who criticized Symphony No. 9.')]),
 (2, 'Beethoven treated his nephew Karl', 'both Karl and Czerny.', 'teaching_and_interference', [
  ('entailment', 'Beethoven entrusted Karl to Czerny but continued interfering, putting pressure on both of them.'),
  ('contradiction', 'After entrusting Karl to Czerny, Beethoven stopped interfering in Karl\'s education.'),
  ('neutral', 'Czerny refused payment for teaching Karl.')]),
 (2, 'Beethoven engaged in a long legal battle', 'his uncle’s excessive interference.', 'custody_roles', [
  ('entailment', 'Beethoven won custody after a prolonged legal dispute with Karl\'s mother.'),
  ('contradiction', 'Karl\'s mother won custody at the end of her legal dispute with Beethoven.'),
  ('neutral', 'The custody dispute lasted exactly five years.')]),
 (3, 'Brief Summery of Classical Era', '- Expanded Use of Dynamics and Expression', 'style_and_comparison', [
  ('entailment', 'Compared with Baroque counterpoint, the Classical era favoured simpler melodies, clear structure and balance.'),
  ('contradiction', 'The Classical era moved toward complex Baroque counterpoint instead of simpler melodies and forms.'),
  ('neutral', 'The Classical orchestra always employed exactly forty musicians.')]),
]


def main():
    if OUT.exists():
        raise SystemExit('Preserve existing draft and user review.')
    source = next(r for r in json.loads((SOURCES/'sources.json').read_text(encoding='utf-8')) if r['id']=='beethoven')
    assert source['proposed_partition']=='validation'
    pages = json.loads((SOURCES/'beethoven_pages.json').read_text(encoding='utf-8'))
    rows=[]
    for page, start, end, category, claims in GROUPS:
        text=' '.join(pages[page-1]['text'].split())
        first=text.index(start); last=text.index(end,first)+len(end)
        context=text[first:last]
        for label,claim in claims:
            rows.append(dict(id=f'beethoven-validation-{len(rows)+1:03}',
                group='document-new-beethoven-validation', filename=source['filename'],
                page=page, category=category, context=context, response=claim,
                suggested_nli_label=label,nli_label=label,human_reviewed=False,
                extraction_ok='',review_decision='',notes='',source_sha256=source['sha256'],
                source='Lecture PDF literal excerpt; whitespace normalized only',
                purpose='development validation only; never training'))
    assert Counter(r['nli_label'] for r in rows)==dict(entailment=8,contradiction=8,neutral=8)
    training=ROOT/'training_data/music_lecture_training_draft_v1/reviewed.jsonl'
    trained=[json.loads(line) for line in training.read_text(encoding='utf-8').splitlines()]
    assert not {r['filename'] for r in rows} & {r['filename'] for r in trained}
    assert not {r['context'] for r in rows} & {r['context'] for r in trained}
    OUT.mkdir(parents=True)
    (OUT/'draft.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf-8')
    with (OUT/'review.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    (OUT/'manifest.json').write_text(json.dumps(dict(examples=len(rows),
        labels=dict(Counter(r['nli_label'] for r in rows)),partition='development validation',
        source_sha256=source['sha256'], reviewed_training_sha256=hashlib.sha256(training.read_bytes()).hexdigest(),
        notes=['Labels are suggestions pending user review; no model predictions used.',
               'Quiz questions are excluded: an unanswered true/false quiz does not establish its statements as facts.',
               'Page 2 extraction has reading-order issues; review the selected literal excerpts against the visual PDF.',
               'A separate document is not proof of independent topics or template families. This becomes development data once used for selection.',
               'Reserved Democratization test text was not accessed.']),indent=2),encoding='utf-8')
    (OUT/'REVIEW.txt').write_text(
        'Review all 24 rows against the cited physical PDF pages, especially page 2 reading order.\n'
        'Set extraction_ok=TRUE only if the selected excerpt accurately represents the PDF.\n'
        'Check nli_label: entailment=supported, contradiction=conflicting, neutral=unspecified.\n'
        'Evaluate the whole claim using only its context. Reported criticism is not the author\'s objective judgment.\n'
        'Set human_reviewed=TRUE after checking. Use review_decision=keep/change/exclude; explain edits or exclusions in notes.\n'
        'Do not enter PASS as a completion marker. Leave uncertain rows unconfirmed.\n'
        'This document is for development validation only, never training. No training has started.\n',encoding='utf-8')
    print(f'Prepared {len(rows)} validation review candidates: {OUT / "review.csv"}')


if __name__=='__main__':
    main()
