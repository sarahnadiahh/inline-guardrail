"""Development diagnostic: reviewed passage versus document retrieval, same model."""
import csv
import hashlib
import json
import os
from pathlib import Path

from pdf_evidence import extract_pages,chunks_for_pages,retrieve,normalize_slide_text,check_pdf_answer
from train_nli import read_examples,classification_metrics

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'training_runs/ideation_retrieval_diagnostic_v1'


def main():
    if OUT.exists() and any(OUT.iterdir()):raise ValueError('Preserve the existing diagnostic report.')
    dataset=ROOT/'training_data/ideation_validation_draft/reviewed.jsonl'
    rows=read_examples(dataset)
    if len(rows)!=36 or any(r.get('human_reviewed') is not True for r in rows):raise ValueError('Expected 36 reviewed cases.')
    pdf=ROOT.parent/'Telegram Desktop/5. Ideation.pdf'
    raw=pdf.read_bytes();pages=extract_pages(raw);chunks=chunks_for_pages(pages)
    for row in rows:
        original=next(p['text'] for p in pages if p['page']==int(row['page']))
        if row['context'].strip()!=original.strip():raise ValueError('Reviewed source differs from current PDF.')
    os.environ['GUARDRAIL_MODEL']='nli-deberta-finetuned-onnx'
    from app import app,GuardrailRequest,verify_claim,validate_demo_pair
    from fastapi.testclient import TestClient
    results=[]
    with TestClient(app):
        for i,row in enumerate(rows,1):
            expected='PASS' if row['nli_label']=='entailment' else 'BLOCK'
            source=normalize_slide_text(row['context']);claim=normalize_slide_text(row['response'])
            validate_demo_pair(source,claim)
            direct=verify_claim(GuardrailRequest(context=source,response=claim)).model_dump()
            # No synthetic question is introduced to influence candidate ranking.
            candidates=retrieve(chunks,row['response'],'')
            workflow=check_pdf_answer(b'',row['response'],'',verify_claim,GuardrailRequest,validate_demo_pair,
                                      pages=pages,structured_claims=[row['response']])
            found=any(c['page']==int(row['page']) for c in candidates)
            accepted=[e for c in workflow['checks'] for e in c['evidence'] if e['verdict']=='PASS']
            if direct['verdict']==expected and workflow['verdict']!=expected:
                lead='Retrieval/candidate-context issue; annotated page '+('present' if found else 'absent')+'. Review exact passages.'
            elif direct['verdict']!=expected:
                lead='Direct-passage interpretation or label issue; inspect before blaming retrieval.'
            else:lead='No verdict disagreement; accepted evidence still needs semantic review.'
            item={**row,'expected':expected,'direct':direct,'workflow':workflow,
                  'candidate_pages':[c['page'] for c in candidates],'annotated_page_in_candidates':found,
                  'accepted_passages':accepted,'investigation_lead':lead}
            results.append(item)
            print(f"{i}/36 {row['id']}: direct={direct['verdict']} workflow={workflow['verdict']} expected={expected}",flush=True)
    gold=[r['expected'] for r in results]
    direct_metrics=classification_metrics(gold,[r['direct']['verdict'] for r in results],('PASS','BLOCK'))
    pipeline_metrics=classification_metrics(gold,[r['workflow']['verdict'] for r in results],('PASS','BLOCK'))
    positives=[r for r in results if r['expected']=='PASS']
    report={'model':'nli-deberta-finetuned-onnx','threshold':.5,'examples':len(results),
        'note':'Development diagnostic on previously used Ideation validation. Labels were reviewed relative to annotated passages, not exhaustively across the document. Document-level errors are provisional until alternate evidence is reviewed. No Gemini/question generation, training, model or deployment changes.',
        'dataset_sha256':hashlib.sha256(dataset.read_bytes()).hexdigest(),'pdf_sha256':hashlib.sha256(raw).hexdigest(),
        'direct_metrics':direct_metrics,'provisional_workflow_metrics':pipeline_metrics,
        'positive_annotated_page_candidate_coverage':sum(r['annotated_page_in_candidates'] for r in positives)/len(positives),
        'results':results}
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/'report.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
    review=[]
    for r in results:
        if r['workflow']['verdict']!=r['expected'] or r['direct']['verdict']!=r['expected']:
            review.append({'id':r['id'],'claim':r['response'],'expected_for_annotated_passage':r['expected'],
                'annotated_page':r['page'],'reviewed_context':r['context'],
                'candidate_pages':json.dumps(r['candidate_pages']),'direct_verdict':r['direct']['verdict'],
                'workflow_verdict':r['workflow']['verdict'],
                'model_checked_passages':json.dumps([{'page':e['page'],'excerpt':e['excerpt'],'verdict':e['verdict']}
                     for c in r['workflow']['checks'] for e in c['evidence']],ensure_ascii=False),
                'document_expected_verdict':'','accepted_evidence_valid':'','failure_stage':'',
                'reviewer_notes':'','human_reviewed':False})
    if review:
        with (OUT/'disagreement_review.csv').open('w',encoding='utf-8-sig',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(review[0]));writer.writeheader();writer.writerows(review)
    lines=['# Ideation retrieval diagnostic','',report['note'],'',
        f"Direct reviewed-passage decisions correct: {sum(a==b for a,b in zip(gold,[r['direct']['verdict'] for r in results]))}/36.",
        f"Workflow decisions matching passage-based labels: {sum(a==b for a,b in zip(gold,[r['workflow']['verdict'] for r in results]))}/36 (provisional).",
        f"Annotated-page coverage among supported claims: {report['positive_annotated_page_candidate_coverage']:.0%}.",
        '', '## Disagreements requiring review','']
    for r in results:
        if r['workflow']['verdict']!=r['expected'] or r['direct']['verdict']!=r['expected']:
            lines.append(f"- {r['id']}: {r['investigation_lead']}")
    if not review:lines.append('No verdict disagreements. Correct verdicts alone do not validate the citations.')
    (OUT/'summary.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('Disagreements:',len(review),'Saved:',OUT/'summary.md',flush=True)


if __name__=='__main__':main()
