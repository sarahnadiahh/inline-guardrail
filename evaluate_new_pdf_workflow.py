"""Frozen PDF retrieval/verdict evaluation through the running /predict API.

Requires completed human review. No Gemini, training, threshold tuning or deployment.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import time
from types import SimpleNamespace

import requests

from pdf_evidence import (check_pdf_answer, chunks_for_pages, extract_pages,
                          normalize_slide_text, retrieve)
from train_nli import classification_metrics

ROOT = Path(__file__).resolve().parent


def reviewed_cases(data):
    with (data / 'review.csv').open(encoding='utf-8-sig', newline='') as stream:
        reviews = list(csv.DictReader(stream))
    if not reviews or len({r['id'] for r in reviews}) != len(reviews):
        raise ValueError('Review must contain unique, nonempty cases.')
    rows = []
    for row in reviews:
        if row['exclude'].strip().lower() == 'true':
            if not row['notes'].strip():
                raise ValueError('Document the reason for each exclusion.')
            continue
        for flag in ('human_reviewed', 'extraction_ok', 'evidence_confirmed'):
            if row[flag].strip().lower() != 'true':
                raise ValueError(f"Review incomplete: {row['id']} / {flag}")
        if row['nli_label'] not in ('entailment', 'contradiction', 'neutral'):
            raise ValueError('Invalid NLI label.')
        row['reference_pages'] = [int(p.strip()) for p in row['reference_pages'].split(';')]
        row['expected'] = 'PASS' if row['nli_label'] == 'entailment' else 'BLOCK'
        rows.append(row)
    if not rows:
        raise ValueError('No retained cases.')
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT/'evaluation/new_pdf_workflow_v1')
    parser.add_argument('--output', type=Path, default=ROOT/'training_runs/new_pdf_workflow_v1')
    parser.add_argument('--url', default='http://127.0.0.1:8000')
    parser.add_argument('--validate-only', action='store_true')
    args = parser.parse_args()
    rows = reviewed_cases(args.data)  # Gate before any network/model evaluation.
    sources = json.loads((args.data/'sources.json').read_text(encoding='utf-8'))
    for filename, source in sources.items():
        raw = Path(source['path']).read_bytes()
        if hashlib.sha256(raw).hexdigest() != source['sha256']:
            raise ValueError(f'Source PDF changed: {filename}')
        source['pages'] = extract_pages(raw)
    for row in rows:
        pages = sources[row['filename']]['pages']
        if not row['reference_pages'] or any(p < 1 or p > len(pages) for p in row['reference_pages']):
            raise ValueError('Invalid physical PDF page annotation.')
        if not any(' '.join(row['reference_excerpt'].split()) in ' '.join(p['text'].split())
                   for p in pages if p['page'] in row['reference_pages']):
            raise ValueError(f"Excerpt is not literal extracted text on an annotated page: {row['id']}")
    if args.validate_only:
        print(f'{len(rows)} reviewed cases validated; no predictions made.')
        return
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError('Preserve the completed evaluation; use a new output directory.')
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        ROOT/'training_runs/deberta_voice_run1/optimized', local_files_only=True)
    base = args.url.rstrip('/')
    client = requests.Session()
    response = client.get(base+'/health', timeout=15); response.raise_for_status()
    health = response.json()
    if health.get('nli_label_order') != ['contradiction', 'entailment', 'neutral'] or health.get('pass_threshold') != .5:
        raise ValueError('API must expose the corrected NLI mapping and fixed threshold 0.5.')

    def validate(context, claim):
        if len(tokenizer(context, claim, truncation=False)['input_ids']) > 512:
            from fastapi import HTTPException
            raise HTTPException(400, 'Pair exceeds 512 tokens.')

    class Prediction(dict):
        def model_dump(self):
            return dict(self)

    def verify(pair):
        validate(pair.context, pair.response)
        response = client.post(base+'/predict', json=vars(pair), timeout=90)
        response.raise_for_status()
        result = response.json()
        if result.get('verdict') not in ('PASS', 'BLOCK'):
            raise ValueError('Invalid API verdict.')
        return Prediction(result)

    results = []; citations = []
    for row in rows:
        pages = sources[row['filename']]['pages']
        candidates = retrieve(chunks_for_pages(pages), row['answer'], row['question'])
        start = time.perf_counter()
        workflow = check_pdf_answer(b'', row['answer'], row['question'], verify,
                                    SimpleNamespace, validate, pages=pages)
        if len(workflow['checks']) != 1:
            raise ValueError('Case expanded into multiple claims; inspect before scoring.')
        workflow_ms = (time.perf_counter()-start)*1000
        # Oracle uses the reviewed, literal passage, not a differently sized full page.
        oracle = verify(SimpleNamespace(context=normalize_slide_text(row['reference_excerpt']),
                                        response=normalize_slide_text(row['answer'])))
        checked = workflow['checks'][0]['evidence']
        gold = set(row['reference_pages'])
        for index, evidence in enumerate(checked):
            page = evidence['page']
            original = next((p['text'] for p in pages if p['page'] == page), '')
            provenance = bool(original) and ' '.join(evidence['excerpt'].split()) in ' '.join(original.split())
            citations.append({'case_id': row['id'], 'citation_index': index+1,
                'filename': row['filename'], 'physical_pdf_page': page,
                'excerpt': evidence['excerpt'], 'provenance_valid': provenance,
                'model_verdict': evidence['verdict'], 'annotated_page': page in gold,
                'semantic_support_confirmed': '', 'notes': ''})
        results.append({**row, 'actual': workflow['verdict'],
            'correct': workflow['verdict'] == row['expected'],
            'retrieved_pages': [p['page'] for p in candidates],
            'reference_retrieved': any(p['page'] in gold for p in candidates),
            'passed_on_reference': any(e['verdict']=='PASS' and e['page'] in gold for e in checked),
            'oracle_verdict': oracle['verdict'], 'oracle_correct': oracle['verdict']==row['expected'],
            'oracle_result': oracle, 'workflow_ms': workflow_ms, 'checks': workflow['checks']})
        print(f"{row['id']}: expected={row['expected']} actual={workflow['verdict']} oracle={oracle['verdict']}", flush=True)
    positive = [r for r in results if r['expected']=='PASS']
    report = {'note': 'First scored run on reviewed cases from these newly supplied PDFs. Assistant-authored cases, not a random population sample. Evaluates local extraction/retrieval and the Docker verifier, not PDF upload UI or Gemini generation. Oracle passage and retrieved chunks differ in length. Reference pages may be non-exhaustive. Citation provenance is structural; semantic correctness still requires citation_review.csv review. Do not train or tune on these results.',
        'api_health': health, 'review_sha256': hashlib.sha256((args.data/'review.csv').read_bytes()).hexdigest(),
        'pdf_sha256': {k:v['sha256'] for k,v in sources.items()},
        'examples': len(results),
        'metrics': classification_metrics([r['expected'] for r in results], [r['actual'] for r in results], ('PASS','BLOCK')),
        'false_pass': sum(r['expected']=='BLOCK' and r['actual']=='PASS' for r in results),
        'false_block': sum(r['expected']=='PASS' and r['actual']=='BLOCK' for r in results),
        'positive_reference_retrieval_at_3': sum(r['reference_retrieved'] for r in positive)/len(positive) if positive else None,
        'positive_pass_on_annotated_page': sum(r['passed_on_reference'] for r in positive)/len(positive) if positive else None,
        'oracle_correct': sum(r['oracle_correct'] for r in results),
        'citation_provenance_valid': sum(c['provenance_valid'] for c in citations),
        'citations_checked': len(citations), 'results': results}
    args.output.mkdir(parents=True)
    (args.output/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    (args.output/'reviewed_cases.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf-8')
    if citations:
        with (args.output/'citation_review.csv').open('w',encoding='utf-8-sig',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(citations[0]));writer.writeheader();writer.writerows(citations)
    lines=['# New PDF workflow evaluation','',report['note'],'',
        f"Cases: {len(results)}; macro-F1: {report['metrics']['macro_f1']:.4f}; false PASS: {report['false_pass']}; false BLOCK: {report['false_block']}.",
        f"Oracle passage correct: {report['oracle_correct']}/{len(results)}.",
        f"Positive reference retrieval@3: {report['positive_reference_retrieval_at_3']}; positive PASS on annotated page: {report['positive_pass_on_annotated_page']}.",
        '', '| Case | Expected | Workflow | Reviewed passage | Retrieved pages |', '|---|---|---|---|---|']
    for r in results:
        lines.append(f"| {r['id']} | {r['expected']} | {r['actual']} | {r['oracle_verdict']} | {r['retrieved_pages']} |")
    (args.output/'summary.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('Report:',args.output/'report.json')


if __name__ == '__main__':
    main()
