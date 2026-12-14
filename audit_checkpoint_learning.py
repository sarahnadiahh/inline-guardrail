"""Offline checkpoint identity/learning diagnosis; never trains or changes serving."""
import csv
import gc
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'training_runs/checkpoint_learning_audit_v1'


def main():
    import torch
    from transformers import AutoModelForSequenceClassification,AutoTokenizer
    from train_nli import classification_metrics
    if OUT.exists():raise ValueError('Preserve completed audit; use a new version.')
    torch.set_num_threads(2)
    with (ROOT/'heldout_eval_details.csv').open(encoding='utf-8-sig',newline='') as stream:
        saved=list(csv.DictReader(stream))
    datasets={'known_40_development':[{'id':r['id'],'context':r['evidence'],'response':r['claim'],
        'nli_label':'entailment' if r['gold_label']=='PASS' else 'neutral'} for r in saved]}
    for key,path in [('target_training','training_data/source_identity_training_draft/reviewed.jsonl'),
                     ('target_validation','training_data/source_identity_validation_draft/reviewed.jsonl')]:
        datasets[key]=[json.loads(s) for s in (ROOT/path).read_text(encoding='utf-8').splitlines() if s.strip()]
        if not all(r.get('human_reviewed') is True for r in datasets[key]):raise ValueError('Unreviewed targets')
    models=[('pretrained','cross-encoder/nli-deberta-v3-small'),
        ('voice','training_runs/deberta_voice_run1/model'),
        ('lecture','training_runs/deberta_lecture_domain_run1/model'),
        ('identity_pilot','training_runs/deberta_identity_pilot_run1/model')]
    report={'note':'Known 40 cases are development diagnostics after repeated inspection; one original PASS label is uncertain. Training-set performance diagnoses learning, not generalization. Target validation was used in pilot checkpoint selection. Score agreement identifies consistency, not historical proof of the original evaluation command. No training, network downloads or serving changes.',
            'models':{}}
    for name,source in models:
        print(f'Loading {name} locally...',flush=True)
        tokenizer=AutoTokenizer.from_pretrained(source,local_files_only=True)
        model=AutoModelForSequenceClassification.from_pretrained(source,local_files_only=True).eval()
        ids={str(v).lower():int(k) for k,v in model.config.id2label.items()}
        if set(ids)!={'contradiction','entailment','neutral'}:raise ValueError('Unexpected NLI class mapping')
        result={'source':source,'class_mapping':ids,'datasets':{}}
        weights=ROOT/source/'model.safetensors'
        if weights.is_file():
            h=hashlib.sha256()
            with weights.open('rb') as stream:
                for block in iter(lambda:stream.read(8*1024*1024),b''):h.update(block)
            result['weights_sha256']=h.hexdigest()
        for key,rows in datasets.items():
            predictions=[]
            for start in range(0,len(rows),8):
                batch=rows[start:start+8]
                inputs=tokenizer([r['context'] for r in batch],[r['response'] for r in batch],
                                 padding=True,truncation=False,return_tensors='pt')
                if inputs['input_ids'].shape[1]>512:raise ValueError('Pair exceeds input limit')
                with torch.inference_mode():probs=torch.softmax(model(**inputs).logits,dim=-1)
                for row,vector in zip(batch,probs):
                    score=float(vector[ids['entailment']])
                    predictions.append({'id':row['id'],'context':row['context'],'claim':row['response'],
                        'gold':'PASS' if row['nli_label']=='entailment' else 'BLOCK',
                        'verdict':'PASS' if score>=.5 else 'BLOCK','pass_probability':score})
            errors=[r for r in predictions if r['gold']!=r['verdict']]
            result['datasets'][key]={'correct':len(rows)-len(errors),'total':len(rows),
                'metrics':classification_metrics([r['gold'] for r in predictions],[r['verdict'] for r in predictions],('PASS','BLOCK')),
                'false_pass':sum(r['gold']=='BLOCK' for r in errors),
                'false_block':sum(r['gold']=='PASS' for r in errors), 'predictions':predictions}
            if key=='known_40_development':
                for field in ['base_prob','ft_prob']:
                    diffs=[abs(p['pass_probability']-float(r[field])) for p,r in zip(predictions,saved)]
                    result[field+'_agreement']={'maximum_absolute_difference':max(diffs),
                        'within_0_001':sum(d<.001 for d in diffs),'total':len(diffs)}
            print(f"{name} / {key}: {len(rows)-len(errors)}/{len(rows)} correct; false PASS={sum(r['gold']=='BLOCK' for r in errors)}",flush=True)
        report['models'][name]=result
        del model,tokenizer;gc.collect()
    OUT.mkdir()
    (OUT/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    lines=['# Checkpoint and learning audit','',report['note'],'',
        '| Model | Known 40 cases | Target training (36) | Target validation (18) |',
        '|---|---:|---:|---:|']
    for name,m in report['models'].items():
        scores=[f"{m['datasets'][key]['correct']}/{m['datasets'][key]['total']}" for key in datasets]
        lines.append('| '+name+' | '+' | '.join(scores)+' |')
    lines+=['','## Agreement with previously saved fine-tuned scores','']
    for name,m in report['models'].items():
        a=m['ft_prob_agreement'];lines.append(f"{name}: {a['within_0_001']}/40 within 0.001; maximum absolute score difference {a['maximum_absolute_difference']:.6f}.")
    (OUT/'summary.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('Report:',OUT/'report.json',flush=True)


if __name__=='__main__':main()
