"""Explain saved workflow failures without rescoring or changing labels."""
import csv
import json
from pathlib import Path

from compare_hard_meaning_pilot import sha

ROOT=Path(__file__).resolve().parent
DIRECTORY=ROOT/'training_runs/beethoven_boundary_workflow_v1'


def main():
    report=json.loads((DIRECTORY/'report.json').read_text(encoding='utf-8'))
    reviewed=json.loads((ROOT/'training_runs/beethoven_context_comparison_v2/report.json').read_text(encoding='utf-8'))
    oracle={r['id']:r for r in reviewed['models']['current_fine_tuned']['predictions']}
    explanations={
        'beethoven-validation-001':(
            'The prototype retrieves a short statement listing harsh traits, but that statement omits the following qualification. Longer retrieved passages do contain the qualification and are still blocked. The reviewed focused passage passes.',
            'Mixed: some candidates omit a required sentence; others contain it but classification changes with surrounding text.'),
        'beethoven-validation-013':(
            'The original retrieved excerpt contains the Symphony No. 5 quotation but omits the journalism heading. Boundary-based retrieval obtains a wider passage with the heading and accepts the claim.',
            'Passage selection/context framing sensitivity, not failure to find the correct page.'),
        'beethoven-validation-016':(
            'Retrieved page-2 passages include both entrusting Karl to Czerny and pressure on Karl and Czerny. They also contain custody material or incomplete neighbouring context. The focused reviewed paragraph passes, while the retrieved versions remain blocked.',
            'Supporting statements were retrieved. Remaining failure is context-sensitive verification; exact mechanism is not established.'),
    }
    cases=[]
    for identifier,(observation,interpretation) in explanations.items():
        arms={}
        for name,arm in report['arms'].items():
            row=next(r for r in arm['results'] if r['id']==identifier)
            evidence=[e for check in row['checks'] for e in check['evidence']]
            arms[name]=dict(verdict=row['actual'],checked_pages=[e['page'] for e in evidence],
                            maximum_support=max(e['pass_probability'] for e in evidence),evidence=evidence)
        cases.append(dict(id=identifier,claim=oracle[identifier]['claim'],
            reviewed_passage_verdict=oracle[identifier]['verdict'],
            reviewed_passage_support=oracle[identifier]['pass_probability'],
            observation=observation,interpretation=interpretation,arms=arms))
    analysis=dict(note='Manual interpretation of saved known-development outputs, not a new evaluation or proof of model internals. Reviewed focused evidence is an oracle diagnostic, not input available automatically to retrieval. No model inference, labels, or production changes.',
        workflow_report_sha256=sha(DIRECTORY/'report.json'),
        focused_report_sha256=sha(ROOT/'training_runs/beethoven_context_comparison_v2/report.json'),cases=cases)
    (DIRECTORY/'failure_analysis.json').write_text(json.dumps(analysis,ensure_ascii=False,indent=2),encoding='utf-8')
    with (DIRECTORY/'failure_analysis.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['id','claim','reviewed_passage_verdict','reviewed_passage_support','observation','interpretation'])
        writer.writeheader();writer.writerows({k:r[k] for k in writer.fieldnames} for r in cases)
    lines=['# Retrieved passages versus reviewed evidence','',analysis['note'],'',
           '| Case | Existing workflow | Boundaries + headings | Focused reviewed passage |',
           '|---|---|---|---|']
    for row in cases:
        lines.append(f"| {row['id']} | {row['arms']['original']['verdict']} | {row['arms']['sentence_boundaries_with_headings']['verdict']} | {row['reviewed_passage_verdict']} ({row['reviewed_passage_support']:.4f}) |")
    for row in cases:
        lines+=['',f"## {row['id']}",'',row['claim'],'',row['observation'],'',row['interpretation']]
    lines+=['','## Implication','',
        'These results do not justify another nearly identical training run or deploying the heading prototype. '
        'The focused evidence can be classified correctly; the unresolved task is selecting a sufficient, compact, subject-bound passage reliably. '
        'A future retrieval experiment should measure evidence coverage separately from final verdict and retain negative controls. '
        'Do not select passage boundaries or accept a claim merely because an NLI score becomes larger. '
        'No gain over the pretrained model is demonstrated by this analysis.']
    (DIRECTORY/'failure_analysis.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('Saved failure_analysis.md, failure_analysis.csv, and failure_analysis.json')


if __name__=='__main__':main()
