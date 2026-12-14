"""Fixed-backend development comparison; no tuning, training, test scoring or deployment."""
import csv
import gc
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent
DATA=ROOT/'training_data/hard_meaning_mix_v1'
OUT=ROOT/'training_runs/hard_meaning_pretrained_comparison_v1'


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()


def main():
    if OUT.exists():raise ValueError('Preserve the completed comparison; choose another version.')
    print('Loading local evaluation libraries...',flush=True)
    import torch
    from transformers import AutoTokenizer,AutoModelForSequenceClassification
    from train_nli import read_examples,classification_metrics
    from huggingface_hub import try_to_load_from_cache
    torch.set_num_threads(2)
    datasets={name:read_examples(DATA/file) for name,file in [
        ('development_validation_371','validation.jsonl'),
        ('regression_guard_54','paraphrase_validation.jsonl'),
        ('target_training_24','focus_training.jsonl')]}
    with (ROOT/'heldout_eval_details.csv').open(encoding='utf-8-sig',newline='') as stream:
        saved=list(csv.DictReader(stream))
    datasets['known_40_development']=[{'id':r['id'],'context':r['evidence'],'response':r['claim'],
        'nli_label':'entailment' if r['gold_label']=='PASS' else 'neutral'} for r in saved]
    training_report=json.loads((ROOT/'training_runs/deberta_hard_meaning_pilot_run1/report.json').read_text(encoding='utf-8'))
    report={'backend':'PyTorch FP32 CPU','threads':2,'batch_size':4,'threshold':.5,
        'selected_step':training_report['selected_step'],
        'note':'Development comparison, not independent final-test evidence. The 371-case validation and 54-case guard were used to select the checkpoint. The 24 training pairs diagnose fitting only. The known 40 cases have been repeatedly inspected and contain one uncertain original PASS label. No model or threshold changes; test set not loaded or scored.',
        'data_sha256':{p.name:sha(p) for p in [DATA/'validation.jsonl',DATA/'paraphrase_validation.jsonl',DATA/'focus_training.jsonl',ROOT/'heldout_eval_details.csv']},
        'models':{}}
    for name,source in [('pretrained','cross-encoder/nli-deberta-v3-small'),
                        ('new_fine_tuned','training_runs/deberta_hard_meaning_pilot_run1/model')]:
        print(f'Loading {name} locally...',flush=True)
        tokenizer=AutoTokenizer.from_pretrained(source,local_files_only=True)
        model=AutoModelForSequenceClassification.from_pretrained(source,local_files_only=True).eval()
        ids={str(v).lower():int(k) for k,v in model.config.id2label.items()}
        if set(ids)!={'contradiction','entailment','neutral'}:raise ValueError('Unexpected class mapping')
        weight=ROOT/source/'model.safetensors'
        if not weight.is_file():
            cached=try_to_load_from_cache(source,'model.safetensors')
            weight=Path(cached) if isinstance(cached,str) else None
        result={'source':source,'class_mapping':ids,'weights_sha256':sha(weight) if weight and weight.is_file() else None,'datasets':{}}
        for key,rows in datasets.items():
            predictions=[]
            for start in range(0,len(rows),4):
                batch=rows[start:start+4]
                inputs=tokenizer([r['context'] for r in batch],[r['response'] for r in batch],
                                 padding=True,truncation=False,return_tensors='pt')
                if inputs['input_ids'].shape[1]>512:raise ValueError('Pair exceeds 512 tokens')
                with torch.inference_mode():scores=model(**inputs).logits.softmax(-1)
                for i,(row,vector) in enumerate(zip(batch,scores)):
                    probability=float(vector[ids['entailment']]);gold='PASS' if row['nli_label']=='entailment' else 'BLOCK'
                    predictions.append({'index':start+i,'id':row.get('id',f'{key}-{start+i}'),
                        'context':row['context'],'claim':row['response'],'gold':gold,
                        'verdict':'PASS' if probability>=.5 else 'BLOCK','pass_probability':probability})
                if (start//4+1)%20==0 or start+4>=len(rows):
                    print(f"{name} / {key}: {len(predictions)}/{len(rows)} scored",flush=True)
            errors=[r for r in predictions if r['gold']!=r['verdict']]
            result['datasets'][key]={'correct':len(rows)-len(errors),'total':len(rows),
                'metrics':classification_metrics([r['gold'] for r in predictions],[r['verdict'] for r in predictions],('PASS','BLOCK')),
                'false_pass':sum(r['gold']=='BLOCK' for r in errors),
                'false_block':sum(r['gold']=='PASS' for r in errors),'predictions':predictions}
        report['models'][name]=result
        del model,tokenizer;gc.collect()
    changes={}
    for key in datasets:
        old=report['models']['pretrained']['datasets'][key]['predictions']
        new=report['models']['new_fine_tuned']['datasets'][key]['predictions']
        gains=[];regressions=[]
        for a,b in zip(old,new):
            if a['verdict']!=a['gold'] and b['verdict']==b['gold']:gains.append(b['id'])
            if a['verdict']==a['gold'] and b['verdict']!=b['gold']:regressions.append(b['id'])
        changes[key]={'gains':gains,'regressions':regressions}
    report['paired_changes']=changes
    # Verify that the evaluated local weights reproduce the selected-step validation decisions.
    selected=next(r for r in training_report['periodic_checks'] if r['step']==training_report['selected_step'])
    expected=selected['validation']['scores']
    actual=report['models']['new_fine_tuned']['datasets']['development_validation_371']['predictions']
    report['selected_checkpoint_parity']={'matching_decisions':sum(
        ('PASS' if a['pass_probability']>=.5 else 'BLOCK')==b['verdict'] for a,b in zip(expected,actual)),
        'total':len(actual),'maximum_score_difference':max(abs(a['pass_probability']-b['pass_probability']) for a,b in zip(expected,actual))}
    OUT.mkdir()
    (OUT/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    lines=['# Pretrained versus new fine-tuned checkpoint','',report['note'],'',
        '| Dataset | Pretrained correct | New correct | Pretrained F1 | New F1 | False PASS (before / after) |',
        '|---|---:|---:|---:|---:|---:|']
    for key in datasets:
        a=report['models']['pretrained']['datasets'][key];b=report['models']['new_fine_tuned']['datasets'][key]
        lines.append(f"| {key} | {a['correct']}/{a['total']} | {b['correct']}/{b['total']} | {a['metrics']['macro_f1']:.4f} | {b['metrics']['macro_f1']:.4f} | {a['false_pass']} / {b['false_pass']} |")
    (OUT/'summary.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('\n'.join(lines),flush=True)
    print('Saved:',OUT/'report.json',flush=True)


if __name__=='__main__':main()
