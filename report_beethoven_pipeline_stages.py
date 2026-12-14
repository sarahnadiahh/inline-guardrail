"""Separate retrieval-page coverage, focused verification, and final decisions."""
import csv
import json
from pathlib import Path

from compare_hard_meaning_pilot import sha
from diagnose_beethoven_pdf_workflow import headed_candidates
from experimental_pdf_passages import boundary_candidates
from pdf_evidence import chunks_for_pages, retrieve

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'training_runs/beethoven_pipeline_stage_audit_v1'


def main():
    if OUT.exists():raise ValueError('Preserve the completed stage audit.')
    data=ROOT/'training_data/beethoven_validation_context_v2/reviewed.jsonl'
    workflow_path=ROOT/'training_runs/beethoven_boundary_workflow_v1/report.json'
    oracle_path=ROOT/'training_runs/beethoven_context_comparison_v2/report.json'
    rows=[json.loads(line) for line in data.read_text(encoding='utf-8').splitlines()]
    workflow=json.loads(workflow_path.read_text(encoding='utf-8'))
    oracle_report=json.loads(oracle_path.read_text(encoding='utf-8'))
    oracle={r['id']:r for r in oracle_report['models']['current_fine_tuned']['predictions']}
    if workflow['weights_sha256']!=oracle_report['models']['current_fine_tuned']['weights_sha256']:
        raise ValueError('Workflow and oracle model weights differ.')
    if oracle_report['data_sha256']!=sha(data):raise ValueError('Reviewed data changed.')
    pages=json.loads((ROOT/'training_data/new_lecture_sources_v1/beethoven_pages.json').read_text(encoding='utf-8'))
    boundary=boundary_candidates(pages)
    providers=dict(original=chunks_for_pages(pages),sentence_boundaries=boundary,
                   sentence_boundaries_with_headings=headed_candidates(pages,boundary))
    arms={}
    flat=[]
    for name,candidates in providers.items():
        saved={r['id']:r for r in workflow['arms'][name]['results']}
        cases=[]
        for row in rows:
            prediction=saved[row['id']]
            candidates_for_claim=retrieve(candidates,row['response'],'')
            evidence=[e for c in prediction['checks'] for e in c['evidence']]
            case=dict(id=row['id'],arm=name,claim=row['response'],expected=prediction['expected'],
                reviewed_page=row['page'],retrieved_pages=[c['page'] for c in candidates_for_claim],
                reviewed_page_in_top3=any(c['page']==row['page'] for c in candidates_for_claim),
                checked_on_reviewed_page=any(e['page']==row['page'] for e in evidence),
                focused_evidence_verdict=oracle[row['id']]['verdict'],
                workflow_verdict=prediction['actual'],workflow_correct=prediction['actual']==prediction['expected'],
                semantic_support_of_retrieved_passages='not automatically established')
            cases.append(case);flat.append(case)
        supported=[r for r in cases if r['expected']=='PASS']
        arms[name]=dict(total=len(cases),supported_cases=len(supported),
            supported_reviewed_page_in_top3=sum(r['reviewed_page_in_top3'] for r in supported),
            focused_evidence_correct=sum(r['focused_evidence_verdict']==r['expected'] for r in cases),
            workflow_correct=sum(r['workflow_correct'] for r in cases),
            false_pass=sum(r['expected']=='BLOCK' and r['workflow_verdict']=='PASS' for r in cases),
            false_block=sum(r['expected']=='PASS' and r['workflow_verdict']=='BLOCK' for r in cases),cases=cases)
    report=dict(note='Post-hoc development stage audit using saved predictions and deterministic retrieval only. No model inference or training. Finding an annotated page does not prove that the retrieved excerpt contains sufficient evidence. Focused reviewed evidence is supplied by a human/assistant annotation and is not available automatically to retrieval. Heading annotations are document-specific. No independent accuracy or fine-tuning-superiority claim.',
        inputs=dict(reviewed_data_sha256=sha(data),workflow_sha256=sha(workflow_path),oracle_sha256=sha(oracle_path)),arms=arms)
    OUT.mkdir(parents=True)
    (OUT/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    with (OUT/'per_case_stages.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(flat[0]));writer.writeheader();writer.writerows(flat)
    lines=['# Beethoven pipeline stages','',report['note'],'',
        '| Workflow | Reviewed page retrieved: supported claims | Focused-evidence correct | Final correct | False PASS / BLOCK |',
        '|---|---:|---:|---:|---:|']
    for name,r in arms.items():
        lines.append(f"| {name} | {r['supported_reviewed_page_in_top3']}/{r['supported_cases']} | {r['focused_evidence_correct']}/{r['total']} | {r['workflow_correct']}/{r['total']} | {r['false_pass']} / {r['false_block']} |")
    lines+=['','## Interpretation','',
        'The reviewed page is only a coarse retrieval target. Use the saved per-case passages to review whether all supporting statements and their subjects were retained. '
        'Focused-evidence success alongside workflow failure identifies an evidence-selection/representation gap; it does not show that the verifier is reliable on arbitrary passages. '
        'Keep the existing demo because neither tested replacement improved overall decisions without regressions. '
        'Before further tuning, specify and review sufficient evidence spans independently of model scores, then evaluate passage coverage and NLI decisions separately on separate documents.']
    (OUT/'summary.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('\n'.join(lines),flush=True)


if __name__=='__main__':main()
