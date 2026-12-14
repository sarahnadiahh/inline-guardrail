"""Offline PDF regression evaluation with explicit reference pages; no Gemini."""
import csv
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parent
OUT = ROOT/'training_runs/pdf_workflow_v1'
DATA = ROOT/'evaluation/pdf_workflow_v1'
TOPICS = [
 ('10. Interfaces.pdf', [8], 'What does WIMP include?',
  'WIMP includes windows, icons, menus, and a pointing device.',
  'The WIMP components exclude menus.'),
 ('10. Interfaces.pdf', [10], 'What are icons used for?',
  'Icons are small pictures representing objects and actions.',
  'Icons are used only to represent folders and never actions.'),
 ('10. Interfaces.pdf', [11], 'What kinds of menus are described?',
  'Menus can be flat, drop-down, or pop-up.',
  'The slides say every menu must be a pop-up menu.'),
 ('10. Interfaces.pdf', [16], 'What do touch interfaces detect?',
  'Touch interfaces detect where physical contact occurs on a display.',
  'Touch interfaces detect contact exclusively through brain waves.'),
 ('10. Interfaces.pdf', [23], 'What are examples of wearable interfaces?',
  'Smartwatches and fitness trackers are examples of wearable interfaces.',
  'The lecture says smartwatches cost exactly 100 dollars.'),
 ('10. Interfaces.pdf', [24], 'What is a shape-changing interface?',
  'A shape-changing interface changes its form according to context or user intention.',
  'A shape-changing interface never changes its physical form.'),
 ('9. Prototyping.pdf', [10], 'How does sketching represent ideas?',
  'Sketching represents design ideas using simple symbols such as boxes.',
  'Sketching requires a fully functioning coded product.'),
 ('9. Prototyping.pdf', [11], 'What is storyboarding?',
  'Storyboarding uses a series of sketches to show a user progressing through a task.',
  'Storyboarding requires exactly twelve sketches for every task.'),
 ('9. Prototyping.pdf', [12], 'Who produces responses in Wizard of Oz prototyping?',
  'A human operator simulates the software response to user input in Wizard of Oz prototyping.',
  'Wizard of Oz prototyping excludes human operators.'),
 ('9. Prototyping.pdf', [19], 'What materials does paper prototyping use?',
  'Paper prototyping uses simple materials such as paper and cardboard.',
  'Paper prototyping must use electronic screens instead of paper.'),
]


def main():
    global OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUT)
    args = parser.parse_args()
    OUT = args.output
    DATA.mkdir(parents=True,exist_ok=True); OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'report.json').exists(): raise ValueError('Preserve the completed report.')
    rows=[]
    for filename,pages,question,positive,negative in TOPICS:
        for expected,answer in [('PASS',positive),('BLOCK',negative)]:
            rows.append(dict(id=f'pdf-{len(rows)+1:03}',filename=filename,reference_pages=pages,
                             question=question,answer=answer,expected=expected,human_reviewed=False))
    path=DATA/'cases.jsonl'
    content=''.join(json.dumps(r)+'\n' for r in rows)
    if path.exists() and path.read_text(encoding='utf-8')!=content: raise ValueError('Frozen data changed')
    path.write_text(content,encoding='utf-8')
    review=DATA/'label_review.csv'
    if not review.exists():
        with review.open('w',encoding='utf-8-sig',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0])+['review_decision','notes'])
            writer.writeheader();writer.writerows(rows)
    os.environ['GUARDRAIL_MODEL']='nli-deberta-finetuned-onnx'
    from app import app,verify_claim,GuardrailRequest,validate_demo_pair
    from fastapi.testclient import TestClient
    from pdf_evidence import extract_pages,check_pdf_answer,normalize_slide_text
    from train_nli import classification_metrics
    sources={}
    for filename in sorted({r['filename'] for r in rows}):
        source=ROOT.parent/filename
        raw=source.read_bytes()
        sources[filename]={'sha256':hashlib.sha256(raw).hexdigest(),'pages':extract_pages(raw)}
    with TestClient(app):
        verify_claim(GuardrailRequest(context='The gate is open.',response='The gate is open.'))
        results=[]
        for row in rows:
            pages=sources[row['filename']]['pages']
            start=time.perf_counter()
            result=check_pdf_answer(b'',row['answer'],row['question'],verify_claim,GuardrailRequest,validate_demo_pair,pages=pages)
            elapsed=(time.perf_counter()-start)*1000
            candidates={e['page'] for c in result['checks'] for e in c['evidence']}
            reference=set(row['reference_pages'])
            # Run the same claim against the annotated page to distinguish retrieval and classifier errors.
            oracle=[]
            for page in pages:
                if page['page'] in reference:
                    oracle.append(verify_claim(GuardrailRequest(context=normalize_slide_text(page['text']),response=row['answer'])).model_dump())
            oracle_verdict='PASS' if any(r['verdict']=='PASS' for r in oracle) else 'BLOCK'
            cited_pass_pages={e['page'] for c in result['checks'] for e in c['evidence'] if e['verdict']=='PASS'}
            results.append({**row,'actual':result['verdict'],'correct':result['verdict']==row['expected'],
                            'retrieved_pages':sorted(candidates),'reference_retrieved':bool(candidates&reference),
                            'supported_on_reference':bool(cited_pass_pages&reference),
                            'oracle_verdict':oracle_verdict,'oracle_correct':oracle_verdict==row['expected'],
                            'workflow_ms':elapsed,'oracle_results':oracle,'checks':result['checks']})
            print(f"{row['id']}: expected={row['expected']} actual={result['verdict']} reference_retrieved={bool(candidates&reference)}",flush=True)
        positive=[r for r in results if r['expected']=='PASS']
        report={'model':'nli-deberta-finetuned-onnx','threshold':.5,'examples':len(rows),
                'note':'Development regression test on previously used slide decks. Assistant-authored labels and reference pages await human review. Not independent final accuracy. No Gemini calls. Reference page sets are non-exhaustive; alternate evidence can be valid. Oracle uses full extracted reference pages, while retrieval classifies chunks.',
                'dataset_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
                'pdf_sha256':{k:v['sha256'] for k,v in sources.items()},
                'metrics':classification_metrics([r['expected'] for r in results],[r['actual'] for r in results],('PASS','BLOCK')),
                'positive_reference_retrieval':sum(r['reference_retrieved'] for r in positive)/len(positive),
                'positive_reference_supported':sum(r['supported_on_reference'] for r in positive)/len(positive),
                'oracle_correct':sum(r['oracle_correct'] for r in results), 'results':results}
        (OUT/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
        summary=['# PDF workflow regression v1','',report['note'],'',
                 f"Accuracy: {report['metrics']['accuracy']:.1%}; macro-F1: {report['metrics']['macro_f1']:.3f}.",
                 f"Annotated page retrieved for supported claims: {report['positive_reference_retrieval']:.0%}.",
                 f"Supported claims passed on an annotated page: {report['positive_reference_supported']:.0%}.",
                 f"Correct decisions using annotated pages directly: {report['oracle_correct']}/{len(rows)}.",'',
                 '| Case | Expected | Actual | Retrieved pages | Annotated page found | Oracle |',
                 '|---|---|---|---|---|---|']
        for r in results:summary.append(f"| {r['id']} | {r['expected']} | {r['actual']} | {r['retrieved_pages']} | {r['reference_retrieved']} | {r['oracle_verdict']} |")
        (OUT/'summary.md').write_text('\n'.join(summary)+'\n',encoding='utf-8')
        print('Report:',OUT/'report.json',flush=True)



if __name__=='__main__':main()
