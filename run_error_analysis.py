"""Explore source extraction, candidate retrieval and interpretation separately.

Does not train or call Gemini. Focused excerpts remain proposals until reviewed.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

from pdf_evidence import extract_pages, chunks_for_pages, retrieve, normalize_slide_text, check_pdf_answer

ROOT=Path(__file__).resolve().parent
DEFAULT_IDS=('pdf-003','analysis-021','analysis-022','analysis-023','analysis-024')


def proposed_excerpt(row, pages):
    reference=set(json.loads(row['reference_pages']))
    chunks=chunks_for_pages([p for p in pages if p['page'] in reference])
    if row['id']=='pdf-003':
        for c in chunks:
            if c.get('passage_kind')=='definition_bullet' and c['excerpt'].startswith('Icons:'):
                return c['excerpt']
    if row['id'] in ('analysis-023','analysis-024'):
        for c in chunks:
            if c.get('passage_kind')=='sentence' and "Russian father" in c['excerpt'] and 'French mother' in c['excerpt']:
                return c['excerpt']
    # Preserve the complete hierarchy for topic membership/equivalence judgments.
    return row['gold_passage_to_review']


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--review',type=Path,default=ROOT/'evaluation/error_analysis_v1/review.csv')
    parser.add_argument('--output',type=Path,default=ROOT/'training_runs/error_analysis_v1')
    args=parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):raise ValueError('Preserve previous outputs; use a new output directory.')
    with args.review.open(encoding='utf-8-sig',newline='') as f: all_rows=list(csv.DictReader(f))
    selected=[r for r in all_rows if r.get('id') in DEFAULT_IDS]
    if len(selected)!=len(DEFAULT_IDS):raise ValueError('Expected all five starting cases exactly once.')
    for r in selected:
        if r['human_reviewed'].strip().lower()!='true':raise ValueError(f"Review flag incomplete: {r['id']}")
        if r['expected_verdict'] not in ('PASS','BLOCK'):raise ValueError('Invalid expected verdict')
    os.environ['GUARDRAIL_MODEL']='nli-deberta-finetuned-onnx'
    from app import app,verify_claim,GuardrailRequest,validate_demo_pair
    from fastapi.testclient import TestClient
    pdfs={};fingerprints={};results=[];review_rows=[]
    for row in selected:
        path=Path(row['pdf_path'])
        if row['filename'] not in pdfs:
            raw=path.read_bytes();pdfs[row['filename']]=extract_pages(raw)
            fingerprints[row['filename']]=hashlib.sha256(raw).hexdigest()
    def classify(text,claim):
        text=normalize_slide_text(text);claim=normalize_slide_text(claim)
        validate_demo_pair(text,claim)
        return verify_claim(GuardrailRequest(context=text,response=claim)).model_dump()
    with TestClient(app):
        for row in selected:
            pages=pdfs[row['filename']]
            reference=set(json.loads(row['reference_pages']))
            full='\n\n'.join(p['text'] for p in pages if p['page'] in reference)
            focused=proposed_excerpt(row,pages)
            if focused not in full:raise ValueError('Proposed excerpt must be a literal source span')
            candidates=retrieve(chunks_for_pages(pages),row['claim'],row['question'])
            full_result=classify(full,row['claim'])
            same=normalize_slide_text(full)==normalize_slide_text(focused)
            focused_result=full_result if same else classify(focused,row['claim'])
            workflow=check_pdf_answer(b'',row['claim'],row['question'],verify_claim,GuardrailRequest,validate_demo_pair,
                                      pages=pages,structured_claims=[row['claim']])
            covered=bool(reference & {c['page'] for c in candidates})
            # This is a lead to investigate, never an automatic human judgment.
            if full_result['verdict']!=row['expected_verdict'] and focused_result['verdict']==row['expected_verdict']:
                lead='Context sensitivity: focused text correct, full page incorrect; verify excerpt validity.'
            elif focused_result['verdict']!=row['expected_verdict']:
                lead='Interpretation or label ambiguity: proposed evidence does not produce the expected decision.'
            elif not covered:
                lead='Possible retrieval miss; annotated pages are not an exhaustive gold set.'
            else:
                lead='No verdict error under these conditions; manually assess cited evidence.'
            results.append({'id':row['id'],'claim':row['claim'],'expected':row['expected_verdict'],
                'reference_pages':sorted(reference),'candidate_pages':[c['page'] for c in candidates],
                'annotated_page_retrieved':covered,'full_page':full_result,'focused_excerpt':focused,
                'focused_equals_full_page':same,'focused_result':focused_result,'workflow':workflow,
                'human_extraction_confirmed':row.get('extraction_ok','').strip().lower()=='true',
                'human_gold_passage_confirmed':row.get('gold_passage_confirmed','').strip().lower()=='true',
                'investigation_lead':lead})
            review_rows.append({'id':row['id'],'filename':row['filename'],'physical_pdf_pages':row['reference_pages'],
                'claim':row['claim'],'expected_verdict':row['expected_verdict'],'proposed_literal_excerpt':focused,
                'extraction_ok':'','focused_excerpt_valid':'','expected_verdict_confirmed':'','reviewer_notes':''})
            print(f"{row['id']}: expected={row['expected_verdict']}, full={full_result['verdict']}, focused={focused_result['verdict']}, workflow={workflow['verdict']}",flush=True)
    args.output.mkdir(parents=True,exist_ok=True)
    report={'model':'nli-deberta-finetuned-onnx','threshold':.5,'review_sha256':hashlib.sha256(args.review.read_bytes()).hexdigest(),
        'pdf_sha256':fingerprints,'note':'Exploratory development run. Existing human_reviewed flags are TRUE but extraction/gold confirmation fields may be blank. Proposed focused excerpts have NOT been human-confirmed. No independent final accuracy claim. No training, Gemini calls, or deployment changes.',
        'results':results}
    (args.output/'report.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
    with (args.output/'focused_review.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(review_rows[0]));writer.writeheader();writer.writerows(review_rows)
    lines=['# Exploratory error analysis','',report['note'],'',
           '| Case | Expected | Full page | Focused excerpt | Complete workflow | Annotated page retrieved |',
           '|---|---|---|---|---|---|']
    for r in results:
        lines.append(f"| {r['id']} | {r['expected']} | {r['full_page']['verdict']} | {r['focused_result']['verdict']} | {r['workflow']['verdict']} | {r['annotated_page_retrieved']} |")
    lines+=['','## Investigation leads','']
    for r in results:lines.append(f"- {r['id']}: {r['investigation_lead']}")
    lines+=['','Do not interpret a retrieved page match as proof of valid evidence. Review the exact excerpt accepted by the workflow.',
            'For any focused excerpt equal to the full page, the two conditions are identical and provide no context-length comparison.',
            'Complete focused_review.csv before treating proposed excerpts as gold evidence. Original review fields were not changed.']
    (args.output/'summary.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('Saved:',args.output/'summary.md',flush=True)


if __name__=='__main__':main()
