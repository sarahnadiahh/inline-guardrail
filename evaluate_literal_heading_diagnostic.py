"""Paired fixed-window heading probes on known development/training examples."""
import gc
import json
from pathlib import Path

from compare_hard_meaning_pilot import sha
from pdf_evidence import normalize_slide_text

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'training_runs/literal_heading_diagnostic_v1'


def main():
    if OUT.exists():raise ValueError('Preserve previous diagnosis.')
    paths=[ROOT/'training_data/haptics_training_draft/reviewed.jsonl',
           ROOT/'training_data/ideation_validation_draft/reviewed.jsonl']
    cases=[]
    for path in paths:
        for line in path.read_text(encoding='utf-8').splitlines():
            row=json.loads(line)
            lines=[s.strip() for s in row['context'].splitlines() if s.strip()]
            if len(lines)<3:raise ValueError('Cannot identify literal source prefix.')
            # This is an explicit document-specific prototype, not a general PDF heading detector.
            prefix='\n'.join(lines[:2])
            body=normalize_slide_text('\n'.join(lines[2:]))
            if not body:raise ValueError('Empty body.')
            words=body.split()
            windows=[]
            for start in range(0,len(words),70):
                windows.append(' '.join(words[start:start+90]))
                if start+90>=len(words):break
            cases.append(dict(id=row['id'],filename=row['filename'],page=row['page'],
                claim=row['response'],gold='PASS' if row['nli_label']=='entailment' else 'BLOCK',
                literal_prefix=prefix,windows=windows,
                original=normalize_slide_text(row['context'])))
    print(f'Prepared {len(cases)} paired cases from two known documents. Loading local libraries...',flush=True)
    import torch
    from transformers import AutoTokenizer,AutoModelForSequenceClassification
    torch.set_num_threads(2)
    report=dict(note='Development diagnostic on previously used Haptics training and Ideation validation data. Not independent accuracy. First two nonempty source lines are treated as a document-specific literal prefix; this is not an automatic heading detector. Body windows and aggregation are identical between bare and headed arms. Original full excerpt is a separate reference. No deployment changes.',
        source_sha256={str(p.relative_to(ROOT)):sha(p) for p in paths},models={})
    for name,source in [('baseline','cross-encoder/nli-deberta-v3-small'),('current_fine_tuned','training_runs/deberta_hard_meaning_pilot_run1/model')]:
        print(f'Loading {name} locally...',flush=True)
        tokenizer=AutoTokenizer.from_pretrained(source,local_files_only=True)
        model=AutoModelForSequenceClassification.from_pretrained(source,local_files_only=True).eval()
        ids={str(v).lower():int(k) for k,v in model.config.id2label.items()}
        if set(ids)!={'entailment','contradiction','neutral'}:raise ValueError('Unexpected label mapping.')
        requests=[]
        for index,case in enumerate(cases):
            requests.append((index,'original',case['original']))
            for window in case['windows']:
                requests.append((index,'bare',window))
                requests.append((index,'headed',normalize_slide_text(case['literal_prefix'])+' '+window))
        scores=[{'original':[],'bare':[],'headed':[]} for _ in cases]
        for start in range(0,len(requests),4):
            batch=requests[start:start+4]
            inputs=tokenizer([r[2] for r in batch],[cases[r[0]]['claim'] for r in batch],padding=True,truncation=False,return_tensors='pt')
            if inputs['input_ids'].shape[1]>512:raise ValueError('Overlength; no silent truncation.')
            with torch.inference_mode():prob=model(**inputs).logits.softmax(-1)[:,ids['entailment']]
            for (index,arm,_),value in zip(batch,prob):scores[index][arm].append(float(value))
            if (start//4+1)%25==0 or start+4>=len(requests):print(f'{name}: {min(start+4,len(requests))}/{len(requests)} pairs',flush=True)
        results=[]
        for case,score in zip(cases,scores):
            arms={arm:dict(pass_probability=max(values),verdict='PASS' if max(values)>=.5 else 'BLOCK',scores=values) for arm,values in score.items()}
            results.append({**case,'arms':arms})
        summary={}
        for arm in ('original','bare','headed'):
            summary[arm]=dict(correct=sum(r['arms'][arm]['verdict']==r['gold'] for r in results),total=len(results),
                false_pass=sum(r['gold']=='BLOCK' and r['arms'][arm]['verdict']=='PASS' for r in results),
                false_block=sum(r['gold']=='PASS' and r['arms'][arm]['verdict']=='BLOCK' for r in results))
        changes={}
        for reference in ('bare','original'):
            changes[reference+'_to_headed']=dict(
                gains=[r['id'] for r in results if r['arms'][reference]['verdict']!=r['gold'] and r['arms']['headed']['verdict']==r['gold']],
                regressions=[r['id'] for r in results if r['arms'][reference]['verdict']==r['gold'] and r['arms']['headed']['verdict']!=r['gold']])
        report['models'][name]=dict(source=source,summary=summary,changes=changes,results=results)
        del tokenizer,model;gc.collect()
    OUT.mkdir(parents=True)
    (OUT/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    lines=['# Literal heading diagnostic','',report['note'],'','| Model | Input | Correct | False PASS | False BLOCK |','|---|---|---:|---:|---:|']
    for name,result in report['models'].items():
        for arm,s in result['summary'].items():lines.append(f"| {name} | {arm} | {s['correct']}/{s['total']} | {s['false_pass']} | {s['false_block']} |")
        lines+=['',name+' paired changes: '+json.dumps(result['changes'])]
    (OUT/'summary.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('\n'.join(lines),flush=True)


if __name__=='__main__':main()
