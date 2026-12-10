"""Fixed-candidate ablation of raw, current and list-marker-preserving evidence.

Development only. Does not alter application normalization or model weights.
"""
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import unicodedata

from pdf_evidence import extract_pages,chunks_for_pages,retrieve,normalize_slide_text

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'training_runs/list_normalization_v1'
BULLETS='\uf0a7\u2022\u25a0\u25a1\u25cf'


def preserve_list_markers(text):
    """Retain boundaries and all numbers; standardize only recognized bullet glyphs.

    Unknown private-use glyphs and replacement characters are left visible, not
    guessed or deleted. Standardizing glyph shapes does not establish hierarchy.
    """
    text=unicodedata.normalize('NFC',text).replace('\u00ad','')
    return re.sub('['+BULLETS+']','- ',text)


def load_cases():
    report=json.loads((ROOT/'training_runs/pdf_workflow_v4_early_exit/report.json').read_text(encoding='utf-8'))
    cases=[{'id':r['id'],'dataset':'pdf_regression','filename':r['filename'],'path':str(ROOT.parent/r['filename']),
            'claim':r['answer'],'question':r['question'],'expected':r['expected'],'pages':r['reference_pages']}
           for r in report['results']]
    confirmation=json.loads((ROOT/'training_runs/error_analysis_v1/review_confirmation.json').read_text(encoding='utf-8'))
    reviewed=ROOT/'training_runs/error_analysis_v1/focused_review.csv'
    if hashlib.sha256(reviewed.read_bytes()).hexdigest()!=confirmation['review_sha256']:raise ValueError('Focused review changed')
    with (ROOT/'evaluation/error_analysis_v1/review.csv').open(encoding='utf-8-sig',newline='') as f:
        for r in csv.DictReader(f):
            if r.get('id','').startswith('analysis-') and r['id'] in confirmation['confirmed_cases']:
                cases.append({'id':r['id'],'dataset':'reviewed_diagnostics','filename':r['filename'],'path':r['pdf_path'],
                    'claim':r['claim'],'question':r['question'],'expected':r['expected_verdict'],'pages':json.loads(r['reference_pages'])})
    for line in (ROOT/'training_data/ideation_validation_draft/reviewed.jsonl').read_text(encoding='utf-8').splitlines():
        if not line.strip():continue
        r=json.loads(line)
        if r.get('human_reviewed') is not True:raise ValueError('Unreviewed Ideation row')
        cases.append({'id':r['id'],'dataset':'ideation_validation','filename':r['filename'],
            'path':str(ROOT.parent/'Telegram Desktop'/r['filename']),'claim':r['response'],'question':'',
            'expected':'PASS' if r['nli_label']=='entailment' else 'BLOCK','pages':[int(r['page'])]})
    if len(cases)!=60:raise ValueError('Expected 60 fixed development cases')
    return cases


def main():
    if OUT.exists() and any(OUT.iterdir()):raise ValueError('Preserve existing experiment output')
    cases=load_cases();docs={}
    for case in cases:
        if case['filename'] not in docs:
            data=Path(case['path']).read_bytes();pages=extract_pages(data)
            docs[case['filename']]={'pages':pages,'chunks':chunks_for_pages(pages),'sha256':hashlib.sha256(data).hexdigest()}
        case['candidates']=retrieve(docs[case['filename']]['chunks'],case['claim'],case['question'])
    transforms={'raw':lambda x:x,'current':normalize_slide_text,'preserve_markers':preserve_list_markers}
    os.environ['GUARDRAIL_MODEL']='nli-deberta-finetuned-onnx'
    from app import app,verify_claim,GuardrailRequest,validate_demo_pair
    from fastapi.testclient import TestClient
    cache={};results=[]
    def classify(context,claim):
        key=(context,normalize_slide_text(claim))
        if key not in cache:
            validate_demo_pair(*key)
            cache[key]=verify_claim(GuardrailRequest(context=key[0],response=key[1])).model_dump()
        return dict(cache[key])
    with TestClient(app):
        for i,case in enumerate(cases,1):
            conditions={}
            for name,transform in transforms.items():
                direct=[];evidence=[]
                for page in docs[case['filename']]['pages']:
                    if page['page'] in case['pages']:
                        model_context=transform(page['text'])
                        direct.append({'page':page['page'],'model_context':model_context,**classify(model_context,case['claim'])})
                for candidate in case['candidates']:
                    model_context=transform(candidate['excerpt'])
                    evidence.append({**candidate,'model_context':model_context,**classify(model_context,case['claim'])})
                conditions[name]={'direct_verdict':'PASS' if any(e['verdict']=='PASS' for e in direct) else 'BLOCK',
                    'workflow_verdict':'PASS' if any(e['verdict']=='PASS' for e in evidence) else 'BLOCK',
                    'direct':direct,'evidence':evidence}
            results.append({**case,'conditions':conditions})
            print(f"{i}/60 {case['id']}: "+' '.join(f"{name}={value['direct_verdict']}/{value['workflow_verdict']}" for name,value in conditions.items()),flush=True)
    summary={};changes=[]
    for group in ('all','pdf_regression','reviewed_diagnostics','ideation_validation'):
        group_rows=results if group=='all' else [r for r in results if r['dataset']==group]
        summary[group]={'examples':len(group_rows),'conditions':{}}
        for mode in transforms:
            summary[group]['conditions'][mode]={}
            for target in ('direct_verdict','workflow_verdict'):
                summary[group]['conditions'][mode][target]={
                    'correct':sum(r['conditions'][mode][target]==r['expected'] for r in group_rows),
                    'false_pass':sum(r['expected']=='BLOCK' and r['conditions'][mode][target]=='PASS' for r in group_rows),
                    'false_block':sum(r['expected']=='PASS' and r['conditions'][mode][target]=='BLOCK' for r in group_rows)}
    for r in results:
        for target in ('direct_verdict','workflow_verdict'):
            before=r['conditions']['current'][target];after=r['conditions']['preserve_markers'][target]
            if before!=after:changes.append({'id':r['id'],'dataset':r['dataset'],'claim':r['claim'],'condition':target,
                'expected':r['expected'],'current':before,'candidate':after,'regression':before==r['expected'] and after!=r['expected']})
    OUT.mkdir(parents=True,exist_ok=True)
    report={'note':'Selected familiar development examples, not independent accuracy. Fixed lexical candidates and claims, same deployed ONNX model/threshold. Only evidence representation varies. Ideation labels are passage-based; alternate document evidence must be reviewed before declaring a workflow false PASS. Raw marker shapes may encode structure the model relies on. Cached duplicate pairs mean timing is not comparable. No training or application changes.',
        'model':'nli-deberta-finetuned-onnx','threshold':.5,'normalizers':list(transforms),
        'pdf_sha256':{name:doc['sha256'] for name,doc in docs.items()},'summary':summary,'changes':changes,
        'unique_inference_pairs':len(cache),'results':results}
    (OUT/'report.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
    if changes:
        with (OUT/'changes.csv').open('w',encoding='utf-8-sig',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(changes[0]));writer.writeheader();writer.writerows(changes)
    lines=['# List normalization comparison','',report['note'],'',
           '| Representation | Direct correct / 60 | Workflow matching labels / 60 | Workflow false PASS |',
           '|---|---:|---:|---:|']
    for name in transforms:
        v=summary['all']['conditions'][name]
        lines.append(f"| {name} | {v['direct_verdict']['correct']} | {v['workflow_verdict']['correct']} | {v['workflow_verdict']['false_pass']} |")
    lines+=['','## Candidate changes against current normalization','']
    for c in changes:lines.append(f"- {c['id']} / {c['condition']}: {c['current']} -> {c['candidate']}, expected {c['expected']}, regression={c['regression']}.")
    if not changes:lines.append('No changed verdicts.')
    lines+=['','No representation was deployed. Review all changed passages and regressions before deciding whether another experiment is justified.']
    (OUT/'summary.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('Saved:',OUT/'summary.md',flush=True)


if __name__=='__main__':main()
