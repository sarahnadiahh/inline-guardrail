"""Prepare source-grounded PDF evaluation drafts; never score or train."""
import csv
import hashlib
import json
from pathlib import Path

from pdf_evidence import extract_pages

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'evaluation/new_pdf_workflow_v1'
TOPICS = [
    ('06_Japanese Colonization.pdf', 4, 'What institution did the Government-General replace?',
     'The Government-General replaced the Residency-General.',
     'The Residency-General replaced the Government-General.',
     'The Government-General employed exactly 500 officials.',
     'The Government-General of Korea', 'Military Rule'),
    ('06_Japanese Colonization.pdf', 12, 'When was the Land Survey Project conducted?',
     'The Land Survey Project took place from 1910 to 1918.',
     'The Land Survey Project took place from 1920 to 1928.',
     'The Land Survey Project cost exactly ten million yen.',
     'Japanese Agricultural Policies', 'Military Rule'),
    ('06_Japanese Colonization.pdf', 18, 'Where was the Joseon Shrine built?',
     'The Joseon Shrine was built on top of Namsan Mountain.',
     'The Joseon Shrine was built at the foot of Namsan Mountain rather than on top.',
     'The Joseon Shrine had exactly twelve entrance gates.',
     'Construction of the Joseon Shrine', 'Cultural Rule'),
    ('06_Japanese Colonization.pdf', 21, 'What triggered the shift to cultural rule?',
     'The March 1st Movement in 1919 triggered the shift to cultural rule.',
     'The shift to cultural rule triggered the March 1st Movement in 1919.',
     'The shift to cultural rule was announced in a speech lasting thirty minutes.',
     'Shift to Cultural Rule', 'Cultural Rule'),
    ('[COM] Week 4 Mozart 1.pdf', 2, 'Where was Mozart born?',
     'Mozart was born in Salzburg.', 'Mozart was born in Vienna rather than Salzburg.',
     'Mozart was born at exactly six in the morning.',
     'Mozart was born in Salzburg', 'archbishop\'s service.'),
    ('[COM] Week 4 Mozart 1.pdf', 2, 'Who trained Wolfgang and Nannerl?',
     'Leopold trained Wolfgang and his older sister Nannerl.',
     'Wolfgang and Nannerl trained Leopold rather than being trained by him.',
     'Leopold gave Wolfgang and Nannerl exactly three music lessons each week.',
     'His father, Leopold', 'child prodigies.'),
    ('[COM] Week 4 Mozart 1.pdf', 2, 'Where did Mozart settle in 1781?',
     'Mozart settled in Vienna in 1781 to pursue a freelance musical career.',
     'Mozart settled in Vienna in 1791 rather than 1781.',
     'Mozart rented a five-room apartment when he settled in Vienna.',
     'At the age of sixteen', 'freelance musician.'),
    ('[COM] Week 4 Mozart 1.pdf', 3, 'When did Mozart receive his salaried court appointment?',
     'Mozart received a salaried appointment as imperial-court chamber music composer in 1787.',
     'Mozart received this salaried court appointment in 1777 rather than 1787.',
     'Mozart received a salary of exactly one thousand florins for his court appointment.',
     'In 1787', 'court Kapellmeister.'),
    ('13. Heuristic Evaluation.pdf', 3, 'How many evaluators are typically recommended?',
     'Three to five evaluators can typically identify about 75 percent of usability problems.',
     'Three to five evaluators always identify every usability problem.',
     'Each heuristic evaluator must have exactly ten years of professional experience.',
     'Heuristic Evaluation\n', '3'),
    ('13. Heuristic Evaluation.pdf', 8, 'How should a system support user control and freedom?',
     'A system should let users undo and redo their actions.',
     'A system should prevent users from undoing or redoing their actions.',
     'A system must retain an undo history of exactly one hundred actions.',
     '3. User control', '8'),
    ('13. Heuristic Evaluation.pdf', 11, 'How does recognition rather than recall reduce memory load?',
     'Making objects, actions, and options visible reduces the user\'s memory load.',
     'Users should have to memorize information from one part of a dialog to another.',
     'Visible options reduce task completion time by exactly forty percent.',
     '6. Recognition', '11'),
    ('13. Heuristic Evaluation.pdf', 14, 'How should error messages be written?',
     'Error messages should use plain language, identify the problem, and suggest a solution.',
     'Error messages should use only error codes instead of plain language.',
     'Every error message must contain exactly twenty words.',
     '9. Recognize', '14'),
]


def main():
    DATA.mkdir(parents=True, exist_ok=True)
    review = DATA / 'review.csv'
    if review.exists():
        raise ValueError('Review already exists; preserve it rather than overwrite user edits.')
    sources = {}
    for filename in sorted({topic[0] for topic in TOPICS}):
        path = ROOT.parent / filename
        raw = path.read_bytes()
        pages = extract_pages(raw)
        sources[filename] = {'path': str(path), 'sha256': hashlib.sha256(raw).hexdigest(),
            'bytes': len(raw), 'page_count': len(pages), 'pages': pages,
            'sparse_pages': [p['page'] for p in pages if len(p['text'].strip()) < 80]}
    rows = []
    for topic in TOPICS:
        filename, page, question, positive, negative, unknown, begin, end = topic
        text = next(p['text'] for p in sources[filename]['pages'] if p['page'] == page)
        start = text.index(begin)
        # Numeric endpoints denote the footer: use the last occurrence.
        stop = text.rfind(end) if end.isdigit() else text.index(end, start + len(begin))
        excerpt = text[start:stop+len(end)]
        if not excerpt.strip():
            raise ValueError('Empty evidence excerpt')
        for label, kind, answer in [('entailment', 'supported_paraphrase', positive),
                                    ('contradiction', 'contradiction', negative),
                                    ('neutral', 'unsupported_detail', unknown)]:
            rows.append({'id': f'newpdf-{len(rows)+1:03}', 'filename': filename,
                'reference_pages': str(page), 'question': question, 'answer': answer,
                'case_type': kind, 'nli_label': label, 'reference_excerpt': excerpt,
                'human_reviewed': False, 'extraction_ok': '', 'evidence_confirmed': '',
                'exclude': False, 'notes': ''})
    with review.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    (DATA / 'draft.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in rows), encoding='utf-8')
    (DATA / 'sources.json').write_text(json.dumps(sources, ensure_ascii=False, indent=2), encoding='utf-8')
    (DATA / 'REVIEW.txt').write_text(
        'Review all 36 cases BEFORE running the evaluation. No predictions have been scored.\n'
        'Use physical PDF pages (first page = 1), not printed slide numbers.\n'
        'Compare reference_excerpt with the actual PDF: set extraction_ok TRUE only if faithful.\n'
        'Check the answer, nli_label and reference_pages. Entailment=PASS; contradiction/neutral=BLOCK.\n'
        'For neutral claims, check the whole document for the added detail, not only the excerpt.\n'
        'evidence_confirmed TRUE means the annotated passage/pages are appropriate for this judgment;\n'
        'it does NOT mean that a BLOCK claim is supported.\n'
        'Set human_reviewed TRUE after your review. Correct mistakes or set exclude TRUE with notes.\n'
        'Suggested reference pages may be non-exhaustive; add alternate valid pages separated by semicolons.\n'
        'This assesses consistency with these sources, not whether the lecture itself is historically correct.\n'
        'Image/diagram content is not extracted. Sparse pages are listed in sources.json.\n'
        'Keep these cases out of training. Do not tune on the final score.\n', encoding='utf-8')
    print(f'Prepared {len(rows)} review cases: {review}')
    for filename, source in sources.items():
        print(filename, 'pages:', source['page_count'], 'sparse pages:', source['sparse_pages'])


if __name__ == '__main__':
    main()
