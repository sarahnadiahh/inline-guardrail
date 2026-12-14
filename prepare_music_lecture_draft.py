"""Draft source-grounded training pairs; labels require human review."""
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCES = ROOT / 'training_data/new_lecture_sources_v1'
OUT = ROOT / 'training_data/music_lecture_training_draft_v1'
# Literal extracted spans, with whitespace normalized only. No invented headings.
GROUPS = [
 ('chopin', 1, 'Frédérique François Chopin', 'awarded a diamond ring.', 'family_and_ages', [
  ('entailment', 'Chopin began formal composition studies with Josef Elsner when he was twelve.'),
  ('contradiction', 'Chopin began formal composition studies with Josef Elsner when he was eight.'),
  ('neutral', 'Chopin received piano lessons from his mother every day.')]),
 ('chopin', 2, 'Settling in Paris, Chopin', 'express his intimate feelings.', 'performance_preference', [
  ('entailment', 'Chopin favoured intimate salon performances and small recitals over large concerts.'),
  ('contradiction', 'Chopin preferred large concerts to salon performances and small recitals.'),
  ('neutral', 'Chopin refused every invitation to perform in a large concert hall.')]),
 ('chopin', 2, "Chopin's music is, in a word", 'all of these genres.', 'genre_categories', [
  ('entailment', 'Waltzes, mazurkas and polonaises are classified as dance pieces in the discussion of Chopin.'),
  ('contradiction', 'Waltzes are classified as a non-dance form in the discussion of Chopin.'),
  ('neutral', 'Chopin composed more waltzes than mazurkas.')]),
 ('chopin', 3, "Chopin's music is expressive", 'relaxed musical expression.', 'rubato', [
  ('entailment', 'Rubato involves pushing and pulling the melody within a tempo to produce a relaxed expression.'),
  ('contradiction', 'Rubato excludes pushing or pulling the melody within a tempo.'),
  ('neutral', 'Chopin required performers to apply rubato to every bar of every composition.')]),
 ('chopin', 3, "Before any heroism", 'Church of the Holy Cross in Warsaw.', 'burial_and_heart', [
  ('entailment', 'Chopin was buried in Paris, while his heart was taken to Warsaw in accordance with his will.'),
  ('contradiction', 'Chopin was buried in Warsaw, while his heart was taken to Paris.'),
  ('neutral', 'Chopin personally selected the person who would transport his heart to Warsaw.')]),
 ('chopin', 3, 'Chopin Piano Competition', "Chopin's native Poland.", 'competition_rules', [
  ('entailment', 'The Chopin Piano Competition began in 1927 and takes place once every five years in Warsaw.'),
  ('contradiction', 'The Chopin Piano Competition takes place every year in Warsaw.'),
  ('neutral', 'Every member of the Chopin Piano Competition jury must be Polish.')]),
 ('russian', 1, 'Sergei Rachmaninoff (1873–1943)', 'his first piano concerto.', 'early_training', [
  ('entailment', 'Rachmaninoff wrote his first piano concerto at seventeen while studying at the Moscow Conservatory.'),
  ('contradiction', 'Rachmaninoff wrote his first piano concerto at four while studying at the Moscow Conservatory.'),
  ('neutral', 'Rachmaninoff performed his first piano concerto publicly on his seventeenth birthday.')]),
 ('russian', 1, 'Sergei Rachmaninoff (1873–1943)', 'present his orchestral and piano works.', 'premiere_and_consequence', [
  ('entailment', 'Harsh criticism of his first symphony was followed by Rachmaninoff losing confidence and stopping composition for more than three years.'),
  ('contradiction', 'The premiere of Rachmaninoff\'s first symphony was warmly received by the musical community.'),
  ('neutral', 'Rachmaninoff stopped playing the piano entirely during the period when he was not composing.')]),
 ('russian', 2, 'Despite having experienced', 'other media.', 'exile_and_output', [
  ('entailment', 'Rachmaninoff composed very little after going into exile in the United States.'),
  ('contradiction', 'Rachmaninoff composed a large quantity of music after going into exile in the United States.'),
  ('neutral', 'Rachmaninoff completed exactly three compositions after going into exile in the United States.')]),
 ('russian', 3, 'Igor Stravinsky (1882-1971)', 'new musical ideas in his work.', 'changing_styles', [
  ('entailment', 'Stravinsky experimented with numerous musical movements rather than remaining within a single style.'),
  ('contradiction', 'Stravinsky remained within one unchanging musical style throughout his career.'),
  ('neutral', 'Jazz was Stravinsky\'s favourite musical movement.')]),
 ('russian', 3, 'Sergei Prokofiev (1891-1953)', 'attractive melodies.', 'musical_characteristics', [
  ('entailment', 'Rhythmic emphasis, percussive elements and appealing melodies contribute to the popularity of many of Prokofiev\'s works.'),
  ('contradiction', 'Prokofiev was neither a composer nor a pianist.'),
  ('neutral', 'Prokofiev wrote all of his popular works for solo percussion.')]),
 ('russian', 4, 'Dmitri Shostakovich (1906-1973)', 'Western Europe, where deconstruction of composition and avant-garde were in vogue.', 'environment_and_style', [
  ('entailment', 'Shostakovich developed a musical world different from Western European music while working in a different musical environment.'),
  ('contradiction', 'Shostakovich was born in the nineteenth century.'),
  ('neutral', 'Shostakovich never travelled to Western Europe.')]),
]


def main():
    if OUT.exists():
        raise SystemExit('Preserve the existing draft and review.')
    sources = {r['id']: r for r in json.loads((SOURCES/'sources.json').read_text(encoding='utf-8'))}
    rows = []
    for key, page, start, end, category, claims in GROUPS:
        source = sources[key]
        assert source['proposed_partition'] == 'train'
        path = SOURCES/f'{key}_pages.json'
        pages = json.loads(path.read_text(encoding='utf-8'))
        text = ' '.join(pages[page-1]['text'].split())
        first = text.index(start)
        last = text.index(end, first) + len(end)
        context = text[first:last]
        for label, claim in claims:
            rows.append(dict(id=f'music-lecture-{len(rows)+1:03}',
                group=f'document-new-music-training-{key}', filename=source['filename'],
                page=page, category=category, context=context, response=claim,
                suggested_nli_label=label, nli_label=label,
                human_reviewed=False, review_decision='', notes='',
                source='Lecture PDF literal excerpt; whitespace normalized only',
                source_sha256=source['sha256'], purpose='training-only draft'))
    assert len(rows) == 36 and Counter(r['nli_label'] for r in rows) == dict(entailment=12, contradiction=12, neutral=12)
    assert len({(r['context'],r['response']) for r in rows}) == len(rows)
    OUT.mkdir(parents=True)
    (OUT/'draft.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf-8')
    with (OUT/'review.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    (OUT/'manifest.json').write_text(json.dumps(dict(examples=len(rows),
        labels=dict(Counter(r['nli_label'] for r in rows)),
        documents=sorted({r['filename'] for r in rows}),
        source_manifest_sha256=hashlib.sha256((SOURCES/'sources.json').read_bytes()).hexdigest(),
        note='Assistant-suggested labels, not human-confirmed. No model predictions used. Validation and test documents not used. Claims concern support within the excerpt, not independent historical truth.'),indent=2),encoding='utf-8')
    (OUT/'REVIEW.txt').write_text(
        'Review 36 rows against the context and cited physical PDF page.\n'
        'entailment = the passage supports the WHOLE claim (PASS).\n'
        'contradiction = the passage conflicts with the claim (BLOCK).\n'
        'neutral = the passage does not establish the claim (BLOCK).\n'
        'Do not use outside historical knowledge to fill gaps. Some slides may contain historical inaccuracies; flag these in notes and exclude if unsuitable.\n'
        'Check nli_label, then set human_reviewed to TRUE only after review.\n'
        'Use review_decision=keep, change, or exclude. Explain changes/exclusions in notes.\n'
        'Do not enter PASS as a review-completion marker. Leave uncertain rows unconfirmed.\n'
        'All rows are training candidates; no model has been trained or scored on this draft.\n',encoding='utf-8')
    print(f'Prepared {len(rows)} review rows: {OUT / "review.csv"}')


if __name__ == '__main__':
    main()
