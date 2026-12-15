"""Paired local PDF retrieval check; no Gemini calls or model training."""
import importlib.util
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import requests
import pdf_evidence as updated
from compare_hard_meaning_pilot import sha

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'training_runs/taxonomy_retrieval_fix_v1'
CASES=[
 ('gui_forward','Graphical User Interfaces are a type of interface.','PASS'),
 ('gui_acronym','Graphical User Interface (GUI) is a type of interface listed in the lecture.','PASS'),
 ('gui_reverse','One type of interface is the Graphical User Interface.','PASS'),
 ('gui_course','The course covers Graphical User Interfaces.','PASS'),
 ('gui_detailed','Graphical User Interfaces include WIMP, Web, and Mobile interfaces.','PASS'),
 ('cli_forward','Command Line Interfaces are a type of interface.','PASS'),
 ('nui_forward','Natural User Interfaces are a type of interface.','PASS'),
 ('tui_forward','Tangible User Interfaces are a type of interface.','PASS'),
 ('multimodal_forward','Multimodal Interfaces are a type of interface.','PASS'),
 ('gui_negation','Graphical User Interfaces are not a type of interface.','BLOCK'),
 ('missing_topic','Olfactory User Interfaces are a type of interface.','BLOCK'),
]


def main():
    global OUT
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,default=OUT)
    args=parser.parse_args();OUT=args.output.resolve()
    if OUT.exists():raise ValueError('Preserve the completed diagnostic.')
    snapshot=ROOT/'.local-share/coverage_retrieval_before_fix.py'
    spec=importlib.util.spec_from_file_location('original_pdf_evidence',snapshot)
    before=importlib.util.module_from_spec(spec);spec.loader.exec_module(before)
    source=Path('C:/Users/User/Downloads/10. Interfaces (1).pdf')
    pages=updated.extract_pages(source.read_bytes())
    client=requests.Session();client.trust_env=False
    response=client.get('http://127.0.0.1:8000/health',timeout=10);response.raise_for_status()
    health=response.json()
    if health.get('nli_label_order')!=['contradiction','entailment','neutral'] or health.get('pass_threshold')!=.5:raise ValueError('Unexpected API mapping or threshold.')
    cache={}
    class Result(dict):
        def model_dump(self):return dict(self)
    def verify(pair):
        key=(pair.context,pair.response)
        if key not in cache:
            result=client.post('http://127.0.0.1:8000/predict',json=vars(pair),timeout=90)
            result.raise_for_status();cache[key]=result.json()
        return Result(cache[key])
    def validate(context,claim):
        # This short diagnostic uses bounded passages. /predict validates its real token limit.
        if not context.strip() or not claim.strip():raise ValueError('Empty pair.')
    report=dict(pdf_sha256=sha(source),original_code_sha256=sha(snapshot),updated_code_sha256=sha(ROOT/'pdf_evidence.py'),api_health=health,
        note='Known Interfaces development diagnostic with assistant-assigned expectations. Same local Docker ONNX verifier for both arms; only local retrieval logic differs. No Gemini, new weights, threshold change, or automatic PASS. /predict is used for inference; the running container still has its previous PDF retrieval until rebuilt.',arms={})
    for name,module in [('before',before),('updated',updated)]:
        rows=[]
        for identifier,claim,expected in CASES:
            workflow=module.check_pdf_answer(b'',claim,'What type interfaces are there?',verify,SimpleNamespace,validate,
                                             pages=pages,structured_claims=[claim])
            rows.append(dict(id=identifier,claim=claim,expected=expected,actual=workflow['verdict'],checks=workflow['checks']))
            print(name,identifier,workflow['verdict'],flush=True)
        report['arms'][name]=dict(correct=sum(r['actual']==r['expected'] for r in rows),total=len(rows),results=rows)
    old=report['arms']['before']['results'];new=report['arms']['updated']['results']
    report['paired_changes']=dict(gains=[b['id'] for a,b in zip(old,new) if a['actual']!=a['expected'] and b['actual']==b['expected']],
        regressions=[b['id'] for a,b in zip(old,new) if a['actual']==a['expected'] and b['actual']!=b['expected']])
    OUT.mkdir(parents=True)
    (OUT/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    lines=['# Forward taxonomy retrieval diagnostic','',report['note'],'','| Claim | Expected | Before | Updated |','|---|---|---|---|']
    for a,b in zip(old,new):lines.append(f"| {b['id']} | {b['expected']} | {a['actual']} | {b['actual']} |")
    lines+=['','Paired changes: '+json.dumps(report['paired_changes'])]
    (OUT/'summary.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('\n'.join(lines),flush=True)


if __name__=='__main__':main()
