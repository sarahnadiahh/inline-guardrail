"""Evaluate reviewed interpretation controls without PDF retrieval or Gemini."""
import csv
import hashlib
import json
import os
from pathlib import Path
import time

from compare_list_normalization import preserve_list_markers
from pdf_evidence import normalize_slide_text

ROOT=Path(__file__).resolve().parent
DATA=ROOT/'evaluation/meaning_controls_v1'
OUT=ROOT/'training_runs/meaning_controls_v1'
LABELS=('contradiction','entailment','neutral')


def main():
    if OUT.exists() and any(OUT.iterdir()):raise ValueError('Preserve completed evaluation; use a new version for changes.')
    path=DATA/'review.csv'
    with path.open(encoding='utf-8-sig',newline='') as f:
        reviews=[r for r in csv.DictReader(f) if r.get('id','').strip()]
    draft={r['id']:r for r in (json.loads(s) for s in (DATA/'draft.jsonl').read_text(encoding='utf-8').splitlines() if s.strip())}
    if len(reviews)!=12 or len({r['id'] for r in reviews})!=12 or {r['id'] for r in reviews}!=set(draft):
        raise ValueError('Expected every draft row exactly once.')
    rows=[];changes=[]
    for review in reviews:
        if review['human_reviewed'].strip().lower()!='true':raise ValueError('Review incomplete')
        if review['nli_label'].strip().lower() not in LABELS:raise ValueError('Invalid NLI label')
        if review.get('review_decision','').strip().lower()=='exclude':continue
        row={**review,'human_reviewed':True,'nli_label':review['nli_label'].strip().lower()}
        if not row['context'].strip() or not row['response'].strip():raise ValueError('Empty pair')
        if row['nli_label']!=draft[row['id']]['nli_label']:
            changes.append({'id':row['id'],'draft_label':draft[row['id']]['nli_label'],'reviewed_label':row['nli_label'],
                            'reviewer_comment':row.get('review_decision','') or row.get('notes','')})
        rows.append(row)
    content=''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows)
    frozen=DATA/'reviewed.jsonl'
    if frozen.exists() and frozen.read_text(encoding='utf-8')!=content:raise ValueError('Preserve frozen reviewed pairs')
    frozen.write_text(content,encoding='utf-8')
    os.environ['GUARDRAIL_MODEL']='nli-deberta-finetuned-onnx'
    import app as serving
    from fastapi.testclient import TestClient
    from train_nli import classification_metrics
    results=[]
    with TestClient(serving.app):
        for row in rows:
            expected='PASS' if row['nli_label']=='entailment' else 'BLOCK'
            variants={'raw':row['context'],'current':normalize_slide_text(row['context']),
                      'preserve_markers':preserve_list_markers(row['context'])}
            cache={};conditions={}
            for name,context in variants.items():
                if context not in cache:
                    claim=normalize_slide_text(row['response'])
                    serving.validate_demo_pair(context,claim)
                    started=time.perf_counter()
                    probabilities=serving.softmax(serving.run_inference(context,claim))[0]
                    elapsed=(time.perf_counter()-started)*1000
                    scores={label:float(probabilities[i]) for i,label in enumerate(LABELS)}
                    cache[context]={'nli_scores':scores,'highest_scoring_nli_label':max(scores,key=scores.get),
                        'pass_probability':scores['entailment'],
                        'verdict':'PASS' if scores['entailment']>=serving.PASS_THRESHOLD else 'BLOCK',
                        'latency_ms':elapsed}
                conditions[name]=dict(cache[context])
            results.append({**row,'expected_verdict':expected,'conditions':conditions,
                            'all_representations_identical':len(set(variants.values()))==1})
            print(f"{row['id']}: expected {expected}; actual {conditions['current']['verdict']}; entailment={conditions['current']['pass_probability']:.4f}",flush=True)
    gold=[r['expected_verdict'] for r in results]
    metrics={name:classification_metrics(gold,[r['conditions'][name]['verdict'] for r in results],('PASS','BLOCK'))
             for name in ('raw','current','preserve_markers')}
    errors=[{'id':r['id'],'group':r['group'],'context':r['context'],'claim':r['response'],
             'expected':r['expected_verdict'],'actual':r['conditions']['current']['verdict'],
             'pass_probability':r['conditions']['current']['pass_probability']}
            for r in results if r['expected_verdict']!=r['conditions']['current']['verdict']]
    OUT.mkdir(parents=True,exist_ok=True)
    report={'model':serving.MODEL_MODE,'threshold':serving.PASS_THRESHOLD,'examples':len(rows),
        'review_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'frozen_sha256':hashlib.sha256(frozen.read_bytes()).hexdigest(),
        'label_changes':changes,'note':'Reviewed development controls authored after known failures. Direct evidence-claim interpretation only. No extraction/retrieval/Gemini, training or deployment changes. Formats that produce identical input are not independent experiments. Three-class scores are descriptive; the definite-June label remains an annotation-policy question, but either reviewed/draft label maps to BLOCK. Do not use these diagnostics as independent final accuracy.',
        'metrics':metrics,'errors':errors,'results':results}
    (OUT/'report.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
    if errors:
        with (OUT/'errors.csv').open('w',encoding='utf-8-sig',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(errors[0]));writer.writeheader();writer.writerows(errors)
    confirmation={'review_sha256':report['review_sha256'],'frozen_sha256':report['frozen_sha256'],'reviewed':len(rows),
                  'excluded':len(reviews)-len(rows),'label_changes':changes,'reviewer_identity':'User review flags; identity not recorded.'}
    (DATA/'review_confirmation.json').write_text(json.dumps(confirmation,indent=2),encoding='utf-8')
    correct=len(rows)-len(errors)
    false_pass=sum(e['expected']=='BLOCK' and e['actual']=='PASS' for e in errors)
    false_block=sum(e['expected']=='PASS' and e['actual']=='BLOCK' for e in errors)
    lines=['# Interpretation-only diagnostic','',report['note'],'',
           f'Correct binary decisions: {correct}/{len(rows)}.',f'False PASS: {false_pass}. False BLOCK: {false_block}.',
           f"Examples with identical input under all three formats: {sum(r['all_representations_identical'] for r in results)}/{len(rows)}.",'',
           '| Case | Expected | Actual | Entailment score |','|---|---|---|---:|']
    for r in results:
        d=r['conditions']['current'];lines.append(f"| {r['id']} | {r['expected_verdict']} | {d['verdict']} | {d['pass_probability']:.4f} |")
    lines+=['','Interpretation errors here cannot be attributed to PDF extraction or retrieval because both were bypassed. Correct decisions here do not guarantee correctness on slide fragments or longer evidence.',
            '', 'Preserve the reviewed labels and inspect errors before choosing a training intervention. No automatic promotion or change to the demo.']
    (OUT/'summary.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(f'Correct: {correct}/{len(rows)}; false PASS: {false_pass}; false BLOCK: {false_block}.',flush=True)


if __name__=='__main__':main()
