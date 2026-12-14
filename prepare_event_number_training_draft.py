"""Draft event/number binding controls from reviewed training-source excerpts."""
import csv
import json
from collections import Counter
from pathlib import Path

from compare_hard_meaning_pilot import sha

ROOT=Path(__file__).resolve().parent
SOURCE=ROOT/'training_data/music_lecture_training_draft_v1/reviewed.jsonl'
OUT=ROOT/'training_data/event_number_training_draft_v1'
GROUPS=[
 ('composition_age','music-lecture-001',[
  ('entailment','At twelve, Chopin started formal composition training under Josef Elsner; his first public recital had taken place at eight.'),
  ('contradiction','Chopin started formal composition training under Josef Elsner at eight and gave his first public recital at twelve.'),
  ('neutral','At twelve, Chopin studied formal composition with Josef Elsner for three hours each day.')]),
 ('recital_age','music-lecture-001',[
  ('entailment','Eight was Chopin\'s age at his first public recital, while twelve was his age at the start of formal composition training.'),
  ('contradiction','Twelve was Chopin\'s age at his first public recital, while eight was his age at the start of formal composition training.'),
  ('neutral','Chopin\'s first public recital lasted eight minutes.')]),
 ('royal_performance_age','music-lecture-001',[
  ('entailment','Chopin performed before Tsar Alexander I when he was fifteen, after giving his first public recital at eight.'),
  ('contradiction','Chopin performed before Tsar Alexander I at eight and gave his first public recital at fifteen.'),
  ('neutral','Chopin performed fifteen pieces before Tsar Alexander I.')]),
 ('lessons_and_concerto','music-lecture-019',[
  ('entailment','Rachmaninoff started piano lessons at four and composed his first piano concerto at seventeen.'),
  ('contradiction','Rachmaninoff started piano lessons at seventeen and composed his first piano concerto at four.'),
  ('neutral','Rachmaninoff\'s first piano concerto contained seventeen movements.')]),
 ('concerto_and_lessons','music-lecture-019',[
  ('entailment','Seventeen refers to Rachmaninoff\'s age when composing his first piano concerto; four refers to his age when beginning piano lessons.'),
  ('contradiction','Four refers to Rachmaninoff\'s age when composing his first piano concerto; seventeen refers to his age when beginning piano lessons.'),
  ('neutral','Rachmaninoff completed his first piano concerto in four weeks.')]),
 ('competition_year_and_interval','music-lecture-016',[
  ('entailment','The Chopin Piano Competition started in 1927, and five years is the interval between competitions.'),
  ('contradiction','The Chopin Piano Competition started in 1927, and one year is the interval between competitions.'),
  ('neutral','Five pianists competed in the first Chopin Piano Competition in 1927.')]),
]


def main():
    if OUT.exists():raise ValueError('Preserve the existing draft and review.')
    original={r['id']:r for r in map(json.loads,SOURCE.read_text(encoding='utf-8').splitlines())}
    rows=[]
    for family,identifier,claims in GROUPS:
        source=original[identifier]
        if source['nli_label']!='entailment':raise ValueError('Unexpected source selection.')
        for label,claim in claims:
            rows.append(dict(id=f'event-number-{len(rows)+1:03}',
                group=source['group'],binding_family=family,filename=source['filename'],page=source['page'],
                context=source['context'],response=claim,suggested_nli_label=label,nli_label=label,
                human_reviewed=False,extraction_ok='',review_decision='',notes='',
                source_example_id=identifier,source_sha256=source['source_sha256'],
                purpose='training-only draft; known training documents and contexts reused'))
    assert len(rows)==18
    assert len({(r['context'],r['response']) for r in rows})==len(rows)
    OUT.mkdir(parents=True)
    (OUT/'draft.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf-8')
    with (OUT/'review.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    (OUT/'manifest.json').write_text(json.dumps(dict(examples=len(rows),
        labels=dict(Counter(r['nli_label'] for r in rows)),unique_contexts=len({r['context'] for r in rows}),
        source_sha256=sha(SOURCE),
        limitation='Six claim families reuse only three literal excerpts from two known training documents. Some forms reverse the same relation and are not independent linguistic diversity. This is a targeted review draft, not sufficient evidence to justify training or claim generalization. No model predictions were used to assign draft labels; the design is informed by the inspected Chopin error.',
        validation_policy='No validation set is created here. Future validation must use different source passages/documents and reviewed event bindings; these rows cannot become independent test data.'),indent=2),encoding='utf-8')
    (OUT/'REVIEW.txt').write_text(
        'Review 18 training candidates. Match each number to the precise event or attribute in the context.\n'
        'entailment: ALL claimed event-number relations are supported.\n'
        'contradiction: the context conflicts with at least one claimed relation.\n'
        'neutral: a number may appear in the context, but the claimed attribute is not established.\n'
        'Check against the cited physical PDF page. Set extraction_ok=TRUE and human_reviewed=TRUE only after review.\n'
        'Use review_decision=keep/change/exclude. Explain uncertainty, edits, or exclusions in notes. Do not use PASS to mark completion.\n'
        'Existing source contexts are deliberately reused for training only. The small draft does not establish improvement, and no training has started.\n',encoding='utf-8')
    print('Prepared 18 candidates; 6 per label; only 3 source excerpts:',OUT/'review.csv')


if __name__=='__main__':main()
