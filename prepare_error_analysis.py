"""Create a stage-by-stage development review; never trains or calls Gemini."""
import csv
import hashlib
import json
from pathlib import Path
import re
import unicodedata

from pdf_evidence import extract_pages, chunks_for_pages, retrieve

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'evaluation/error_analysis_v1'


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    review=OUT/'review.csv'
    if review.exists():raise ValueError('Review already exists; preserve your annotations.')
    current=json.loads((ROOT/'training_runs/pdf_workflow_v4_early_exit/report.json').read_text(encoding='utf-8'))
    previous=json.loads((ROOT/'training_runs/pdf_workflow_v1/report.json').read_text(encoding='utf-8'))
    old={r['id']:r for r in previous['results']}
    downloads=ROOT.parent
    music=next(p for p in (downloads/'Telegram Desktop').glob('*.pdf')
               if 'Tchaikovsky' in unicodedata.normalize('NFKC',p.name))
    sources={'10. Interfaces.pdf':downloads/'10. Interfaces.pdf',
             '9. Prototyping.pdf':downloads/'9. Prototyping.pdf',music.name:music}
    pages={name:extract_pages(path.read_bytes()) for name,path in sources.items()}
    rows=[]
    for item in current['results']:
        historical=old[item['id']]
        assert (historical['filename'],historical['answer'],historical['expected'])==(item['filename'],item['answer'],item['expected'])
        checks=item['checks']
        candidates=retrieve(chunks_for_pages(pages[item['filename']]),item['answer'],item['question'])
        reference=set(item['reference_pages'])
        original='\n\n'.join(p['text'] for p in pages[item['filename']] if p['page'] in reference)
        # Do not infer contradiction vs neutral from the old binary BLOCK label.
        rows.append(dict(id=item['id'],filename=item['filename'],pdf_path=str(sources[item['filename']]),
            question=item['question'],claim=item['answer'],expected_verdict=item['expected'],
            suggested_nli_label='entailment' if item['expected']=='PASS' else '',
            reference_pages=json.dumps(sorted(reference)),extracted_reference_text=original,
            gold_passage_to_review=original,
            historical_verdict=historical['actual'],historical_gold_page_verdict=historical['oracle_verdict'],
            later_snapshot_verdict=item['actual'],later_snapshot_gold_page_verdict=item['oracle_verdict'],
            current_retrieval_pages=json.dumps([c['page'] for c in candidates]),
            annotated_page_in_current_candidates=bool({c['page'] for c in candidates}&reference),
            later_snapshot_evidence=json.dumps([{'page':e['page'],'verdict':e['verdict'],'score':e['pass_probability'],
                                                'excerpt':e['excerpt']} for c in checks for e in c['evidence']],ensure_ascii=False),
            extraction_ok='',gold_passage_confirmed='',displayed_evidence_valid='',failure_stage='',
            reviewer_notes='',human_reviewed=False,
            provenance='Existing reviewed binary case. Historical classifier outputs; retrieval recomputed without inference. Not independent final evaluation.'))
    extras=[
        ('10. Interfaces.pdf',3,'Which interfaces does the lecture cover?',
         'The lecture covers Multimodal Interface.','PASS','entailment',
         'Known retrieval/wording problem. Confirm page 3 explicitly lists the topic.'),
        ('10. Interfaces.pdf',3,'Are multimodal and shareable interfaces identical?',
         'Multimodal interfaces and shareable interfaces mean exactly the same thing.','BLOCK','neutral',
         'Draft: the topic list does not establish equivalence. Check hierarchy against the actual slide, not just word presence.'),
        (music.name,1,'What is the full name of Tchaikovsky?',
         "Pyotr Ilyich Tchaikovsky's full name is Pyotr Ilyich Tchaikovsky.",'PASS','entailment',
         'Known long-context false BLOCK. Compare the full page with a focused literal opening passage.'),
        (music.name,1,'What is the full name of Tchaikovsky?',
         "Pyotr Ilyich Tchaikovsky's full name is Anton Rubinstein.",'BLOCK','contradiction',
         'Incorrect identity control. Do not make a claim pass simply because both names appear elsewhere in the document.'),
    ]
    for filename,page,question,claim,expected,label,note in extras:
        text=next(p['text'] for p in pages[filename] if p['page']==page)
        candidates=retrieve(chunks_for_pages(pages[filename]),claim,question)
        row={key:'' for key in rows[0]}
        row.update(id=f'analysis-{len(rows)+1:03}',filename=filename,pdf_path=str(sources[filename]),
                   question=question,claim=claim,expected_verdict=expected,suggested_nli_label=label,
                   reference_pages=json.dumps([page]),extracted_reference_text=text,gold_passage_to_review=text,
                   current_retrieval_pages=json.dumps([c['page'] for c in candidates]),
                   annotated_page_in_current_candidates=any(c['page']==page for c in candidates),
                   reviewer_notes=note,human_reviewed=False,
                   provenance='Assistant-authored draft diagnostic on a familiar document. Expected label and evidence require review. No new model prediction generated.')
        rows.append(row)
    with review.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    manifest={'cases':len(rows),'legacy_reviewed_binary_cases':20,'new_draft_diagnostics':4,
              'pdf_sha256':{name:hashlib.sha256(path.read_bytes()).hexdigest() for name,path in sources.items()},
              'historical_reports':['training_runs/pdf_workflow_v1/report.json','training_runs/pdf_workflow_v4_early_exit/report.json'],
              'scope':'Development error analysis only. Current retrieval recomputed independently of early-exit evidence. Classifier columns are labelled historical snapshots, not fresh inference.',
              'review':'extraction_ok and displayed_evidence_valid must be judged by a human against original PDF. A page match alone is not valid evidence.',
              'next':'Review and select tight literal gold passages before running paired full-page vs gold-passage verification. No training or Gemini requests made.'}
    (OUT/'manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False),encoding='utf-8')
    print(f'Prepared {len(rows)} stage-analysis rows: {review}')


if __name__=='__main__':main()
