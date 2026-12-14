"""Freeze human review and summarize saved predictions without model reruns."""
import csv
import hashlib
import json
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

from train_nli import classification_metrics

ROOT=Path(__file__).resolve().parent
BASE=ROOT/'reports/final_evaluation_review'
OUT=BASE/'reviewed_labels_v1'


def metrics(rows, original):
    gold=[r['reviewed_label'].strip().upper() for r in rows]
    result={}
    for name,field in [('pretrained','base_pred'),('finetuned','ft_pred')]:
        predictions=[original[r['id']][field] for r in rows]
        result[name]={**classification_metrics(gold,predictions,('PASS','BLOCK')),
            'correct':sum(a==b for a,b in zip(gold,predictions)), 'total':len(rows),
            'false_pass':sum(a=='BLOCK' and b=='PASS' for a,b in zip(gold,predictions)),
            'false_block':sum(a=='PASS' and b=='BLOCK' for a,b in zip(gold,predictions))}
    return result


def main():
    if OUT.exists():raise ValueError('Preserve completed review; use another version.')
    review=BASE/'heldout_label_review.csv'
    with review.open(encoding='utf-8-sig',newline='') as stream:rows=list(csv.DictReader(stream))
    predictions=ROOT/'heldout_eval_details.csv'
    with predictions.open(encoding='utf-8-sig',newline='') as stream:original={r['id']:r for r in csv.DictReader(stream)}
    if len(rows)!=40 or {r['id'] for r in rows}!=set(original):raise ValueError('Case IDs changed.')
    for row in rows:
        if row['human_reviewed'].strip().upper()!='TRUE':raise ValueError('Review pending.')
        if row['reviewed_label'].strip().upper() not in ('PASS','BLOCK'):raise ValueError('Invalid label.')
        if row['evidence_sufficient'].strip().upper() not in ('TRUE','FALSE'):raise ValueError('Invalid evidence flag.')
        if any(row[k]!=original[row['id']][k] for k in ('evidence','claim')):raise ValueError('Original pair changed.')
    confirmed=[r for r in rows if r['evidence_sufficient'].strip().upper()=='TRUE']
    uncertain=[r for r in rows if r not in confirmed]
    report={'review_sha256':hashlib.sha256(review.read_bytes()).hexdigest(),
        'saved_predictions_sha256':hashlib.sha256(predictions.read_bytes()).hexdigest(),
        'method':'Recalculated from saved binary predictions; no model inference, training, threshold change or label substitution. Human review flags document user confirmation, not independent adjudication.',
        'limitation':'Evidence-sufficiency review occurred after predictions were available. The 39-case subset is a post-hoc sensitivity analysis, not a new independent test or proof of improved model accuracy. Retain the original 40-case result alongside it. Evaluated PyTorch checkpoint identity remains dependent on the original run log.',
        'all_40_under_recorded_labels':metrics(rows,original),
        'confirmed_evidence_subset':metrics(confirmed,original),
        'uncertain_cases':uncertain,
        'remaining_confirmed_misses':[r['id'] for r in confirmed
             if original[r['id']]['ft_pred']!=r['reviewed_label'].strip().upper()]}
    OUT.mkdir()
    (OUT/'metrics.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    (OUT/'reviewed_snapshot.csv').write_bytes(review.read_bytes())
    (OUT/'confirmed_cases.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in confirmed),encoding='utf-8')
    full=report['all_40_under_recorded_labels']['finetuned'];subset=report['confirmed_evidence_subset']['finetuned']
    lines=['# Completed held-out label review','',report['method'],'',report['limitation'],'',
        '| Set | Correct (both models) | Accuracy | Macro-F1 | False PASS | False BLOCK |',
        '|---|---|---:|---:|---:|---:|']
    for title,m in [('Original 40, one uncertain label',full),('39 confirmed-evidence cases (post-hoc)',subset)]:
        lines.append(f"| {title} | {m['correct']}/{m['total']} | {m['accuracy']:.1%} | {m['macro_f1']:.4f} | {m['false_pass']} | {m['false_block']} |")
    lines+=['','Uncertain: '+', '.join(r['id'] for r in uncertain)+'.',
        'Remaining confirmed misses: '+', '.join(report['remaining_confirmed_misses'])+'.',
        'Neither model improved relative to the other on either view. Original scores and data remain unchanged.']
    (OUT/'summary.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    # Add review findings to a new Word copy, retaining all original result tables.
    source=BASE/'Inline Guardrail Evaluation Report - Corrected.docx'
    with ZipFile(source) as document:
        xml=document.read('word/document.xml').decode('utf-8')
        from xml.sax.saxutils import escape
        appendix=[
            'Completed Human Label Review — Supplementary Analysis',
            f'All 40 cases are marked reviewed. Thirty-nine have sufficient supplied evidence; moz_para_04 remains insufficient because the excerpt does not establish “string quartets” and uses an unresolved subject. No original labels or predictions were changed.',
            f'The original 40-case score remains 35/40 (87.5%), macro-F1 {full["macro_f1"]:.4f}, zero false PASS and five false BLOCK under the recorded labels. One of those five PASS-labelled misses is the uncertain case.',
            f'On the 39 confirmed-evidence cases, both models score {subset["correct"]}/39 ({subset["accuracy"]:.1%}), macro-F1 {subset["macro_f1"]:.4f}, zero false PASS and four false BLOCK. This is a post-hoc subset analysis, not an independent improvement or replacement for the original score.',
            'The preceding references to pending label review should be read with this completed-review qualification. Checkpoint run metadata and semantic citation review remain separate limitations.',
            report['limitation']]
        block=''.join('<w:p><w:r><w:t>'+escape(p)+'</w:t></w:r></w:p>' for p in appendix)
        if '<w:sectPr' in xml:xml=xml.replace('<w:sectPr',block+'<w:sectPr',1)
        else:xml=xml.replace('</w:body>',block+'</w:body>')
        ET.fromstring(xml)
        target=OUT/'Inline Guardrail Evaluation Report - Review Completed.docx'
        with ZipFile(target,'w') as revised:
            for item in document.infolist():
                revised.writestr(item,xml.encode('utf-8') if item.filename=='word/document.xml' else document.read(item.filename))
    print('\n'.join(lines))
    print('Updated Word report:',target)


if __name__=='__main__':main()
