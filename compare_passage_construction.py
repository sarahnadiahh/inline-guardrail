"""Controlled development ablation: fixed candidates/model, structural labels only.

Experimental cleanup is NOT used by the application. No training or Gemini calls.
"""
import csv
import hashlib
import json
import os
from collections import Counter
from pathlib import Path
import re

from pdf_evidence import extract_pages, chunks_for_pages, retrieve, normalize_slide_text

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'training_runs/passage_construction_v1'


def repeated_headers(pages):
    starts=[p['text'].strip().splitlines()[0].strip() for p in pages if p['text'].strip()]
    counts=Counter(starts)
    return {line for line,count in counts.items()
            if count>=3 and count>=len(starts)/2 and re.match(r'^\d+\.\s+\S',line)}


def clean_structure(text,page_number,headers):
    """Only boundary page labels and numeric prefixes of repeated slide headers.

    Keep all body numbers, heading words, punctuation, list items and qualifiers.
    This may be inappropriate for questions about numbering, so remains experimental.
    """
    lines=text.splitlines()
    while lines and not lines[0].strip():lines.pop(0)
    while lines and not lines[-1].strip():lines.pop()
    if lines and lines[0].strip()==str(page_number):lines.pop(0)
    if lines and lines[-1].strip()==str(page_number):lines.pop()
    if lines and lines[0].strip() in headers:
        lines[0]=re.sub(r'^\s*\d+\.\s+','',lines[0],count=1)
    return '\n'.join(lines)


def main():
    if OUT.exists() and any(OUT.iterdir()):raise ValueError('Preserve previous experiment output.')
    old=json.loads((ROOT/'training_runs/pdf_workflow_v4_early_exit/report.json').read_text(encoding='utf-8'))
    confirmed=json.loads((ROOT/'training_runs/error_analysis_v1/review_confirmation.json').read_text(encoding='utf-8'))
    review_path=ROOT/'training_runs/error_analysis_v1/focused_review.csv'
    if hashlib.sha256(review_path.read_bytes()).hexdigest()!=confirmed['review_sha256']:
        raise ValueError('Focused review changed; reconfirm it before comparing.')
    all_cases=[]
    for row in old['results']:
        all_cases.append({'id':row['id'],'filename':row['filename'],'pdf_path':str(ROOT.parent/row['filename']),
            'claim':row['answer'],'question':row['question'],'expected':row['expected'],'reference_pages':row['reference_pages']})
    with (ROOT/'evaluation/error_analysis_v1/review.csv').open(encoding='utf-8-sig',newline='') as f:
        for row in csv.DictReader(f):
            if row.get('id','').startswith('analysis-') and row['id'] in confirmed['confirmed_cases']:
                all_cases.append({'id':row['id'],'filename':row['filename'],'pdf_path':row['pdf_path'],
                    'claim':row['claim'],'question':row['question'],'expected':row['expected_verdict'],
                    'reference_pages':json.loads(row['reference_pages'])})
    pairs=[(r['filename'],r['claim']) for r in all_cases]
    if len(set(pairs))!=len(pairs):raise ValueError('Duplicate case in experiment')
    documents={}
    for row in all_cases:
        if row['filename'] not in documents:
            path=Path(row['pdf_path']);raw=path.read_bytes();pages=extract_pages(raw)
            documents[row['filename']]={'pages':pages,'headers':repeated_headers(pages),
                'sha256':hashlib.sha256(raw).hexdigest()}
    # Freeze retrieval candidates before either input-construction treatment.
    for row in all_cases:
        row['candidates']=retrieve(chunks_for_pages(documents[row['filename']]['pages']),row['claim'],row['question'])
    os.environ['GUARDRAIL_MODEL']='nli-deberta-finetuned-onnx'
    from app import app,verify_claim,GuardrailRequest,validate_demo_pair
    from fastapi.testclient import TestClient
    cache={};results=[]
    def predict(context,claim):
        key=(normalize_slide_text(context),normalize_slide_text(claim))
        if key not in cache:
            validate_demo_pair(*key)
            cache[key]=verify_claim(GuardrailRequest(context=key[0],response=key[1])).model_dump()
        return dict(cache[key])
    with TestClient(app):
        for row in all_cases:
            doc=documents[row['filename']];conditions={}
            for mode in ('current','structural_cleanup'):
                full=[];evidence=[]
                def context_for(text,page):return text if mode=='current' else clean_structure(text,page,doc['headers'])
                for page in doc['pages']:
                    if page['page'] in row['reference_pages']:
                        context=context_for(page['text'],page['page'])
                        full.append({'page':page['page'],'model_context':normalize_slide_text(context),
                                     **predict(context,row['claim'])})
                # Score all frozen candidates in both treatments to inspect evidence
                # changes. Deployment early-exit only affects work, not any-PASS rule.
                for candidate in row['candidates']:
                    context=context_for(candidate['excerpt'],candidate['page'])
                    evidence.append({**candidate,'model_context':normalize_slide_text(context),
                                     **predict(context,row['claim'])})
                conditions[mode]={
                    'full_page_verdict':'PASS' if any(e['verdict']=='PASS' for e in full) else 'BLOCK',
                    'workflow_verdict':'PASS' if any(e['verdict']=='PASS' for e in evidence) else 'BLOCK',
                    'full_pages':full,'evidence':evidence}
            results.append({**row,'conditions':conditions})
            print(row['id'],'full:',conditions['current']['full_page_verdict'],'->',conditions['structural_cleanup']['full_page_verdict'],
                  'workflow:',conditions['current']['workflow_verdict'],'->',conditions['structural_cleanup']['workflow_verdict'],flush=True)
    changes=[];summary={}
    for target in ('full_page_verdict','workflow_verdict'):
        summary[target]={}
        for mode in ('current','structural_cleanup'):
            summary[target][mode]={'correct':sum(r['conditions'][mode][target]==r['expected'] for r in results),
                'false_pass':sum(r['expected']=='BLOCK' and r['conditions'][mode][target]=='PASS' for r in results),
                'false_block':sum(r['expected']=='PASS' and r['conditions'][mode][target]=='BLOCK' for r in results)}
        for row in results:
            before=row['conditions']['current'][target];after=row['conditions']['structural_cleanup'][target]
            if before!=after:changes.append({'id':row['id'],'condition':target,'before':before,'after':after,
                'expected':row['expected'],'regression':before==row['expected'] and after!=row['expected']})
    OUT.mkdir(parents=True,exist_ok=True)
    report={'model':'nli-deberta-finetuned-onnx','threshold':.5,'cases':len(results),
        'note':'Selected, familiar development cases; not independent accuracy. Frozen lexical candidates, same model/threshold. Cleanup removes only boundary labels matching physical page numbers and numerical prefixes of repeated first-line headings. Semantic safety of label removal for numbering questions is not established. No application changes. Cached identical pairs mean this is not a latency experiment.',
        'pdf_sha256':{name:doc['sha256'] for name,doc in documents.items()},
        'headers_detected':{name:sorted(doc['headers']) for name,doc in documents.items()},
        'summary':summary,'changes':changes,'unique_inference_pairs':len(cache),'results':results}
    (OUT/'report.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
    lines=['# Passage construction experiment','',report['note'],'',
        '| Condition | Current correct | Cleaned correct | Current false PASS | Cleaned false PASS |',
        '|---|---:|---:|---:|---:|']
    for target,methods in summary.items():
        a,b=methods['current'],methods['structural_cleanup']
        lines.append(f"| {target} | {a['correct']}/{len(results)} | {b['correct']}/{len(results)} | {a['false_pass']} | {b['false_pass']} |")
    lines+=['','## Changed decisions','']
    for c in changes:lines.append(f"- {c['id']} / {c['condition']}: {c['before']} -> {c['after']}; expected {c['expected']}; regression={c['regression']}.")
    if not changes:lines.append('No verdict changes.')
    lines+=['','Before deployment, inspect all changed evidence and add controls involving legitimate numbers, dates, list structure and heading references. No automatic model or pipeline update was made.']
    (OUT/'summary.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':main()
