"""Bounded in-memory fitting diagnostic. Never save or deploy trained weights."""
import gc
import argparse
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent
DATA=ROOT/'training_data/hard_meaning_mix_v1'
OUT=ROOT/'training_runs/small_set_fit_diagnostic_v1'
SOURCE=ROOT/'training_runs/deberta_hard_meaning_pilot_run1/model'


def sha(path):
    result=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(8*1024*1024),b''):result.update(block)
    return result.hexdigest()


def main():
    global DATA,OUT
    parser=argparse.ArgumentParser()
    parser.add_argument('--broader-numeric',action='store_true')
    parser.add_argument('--last-layers',type=int,default=2)
    args=parser.parse_args()
    if args.last_layers<=0:parser.error('last-layers must be positive')
    max_steps=48 if args.broader_numeric else 96
    if args.broader_numeric:
        DATA=ROOT/'training_data/broader_numeric_mix_v1'
        OUT=ROOT/'training_runs/broader_numeric_fit_diagnostic_v1'
        if args.last_layers!=2:
            OUT=ROOT/f'training_runs/broader_numeric_fit_layers{args.last_layers}_v1'
    elif args.last_layers!=2:
        OUT=ROOT/f'training_runs/small_set_fit_layers{args.last_layers}_v1'
    if OUT.exists():raise ValueError('Preserve completed diagnostic; choose another version.')
    print('Loading local fitting-diagnostic dependencies; no weights will be saved.',flush=True)
    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoTokenizer,AutoModelForSequenceClassification
    from tqdm.auto import tqdm
    from train_nli import read_examples,audit_splits,classification_metrics,configure_trainable_layers,set_training_mode
    torch.manual_seed(42);torch.set_num_threads(2)
    datasets={name:read_examples(DATA/file) for name,file in [
        ('training','focus_training.jsonl'),('regression_guard','paraphrase_validation.jsonl'),
        ('development_validation','validation.jsonl')]}
    audit=audit_splits(datasets)
    if not all(row.get('human_reviewed') is True for row in datasets['training']):raise ValueError('Training review incomplete')
    tokenizer=AutoTokenizer.from_pretrained(SOURCE,local_files_only=True)
    model=AutoModelForSequenceClassification.from_pretrained(SOURCE,local_files_only=True).eval()
    ids={str(v).lower():int(k) for k,v in model.config.id2label.items()}
    if set(ids)!={'entailment','contradiction','neutral'}:raise ValueError('Invalid label mapping')
    configuration=configure_trainable_layers(model,args.last_layers)
    source_hash=sha(SOURCE/'model.safetensors')
    report={'source':str(SOURCE.relative_to(ROOT)),'source_sha256_before':source_hash,
        'settings':{'max_steps':max_steps,'batch_size':4,'lr':1e-5,'seed':42,'last_layers':args.last_layers,
                    'teacher_weight':0,'general_replay':False,'weight_decay':.01,'gradient_clip':1},
        'note':f'Deliberate training-set fitting diagnostic, not a candidate accuracy experiment. Only the {len(datasets["training"])} reviewed focused training rows receive gradients. Stronger learning rate and repeated exposure, without general-data replay or teacher preservation, test learnability. Validation/guard/probes are measurement only. No weights are saved or deployed. A good training score may be memorization. All evaluation sets here are known development data.',
        'data_audit':audit,'trainable_configuration':configuration,'checks':[],'optimizer_steps':0}
    encoded={}
    for name,rows in datasets.items():
        items=[]
        for row in rows:
            item=tokenizer(row['context'],row['response'],truncation=False)
            if len(item['input_ids'])>512:raise ValueError('Overlength input')
            items.append({**item,'labels':ids[row['nli_label']]})
        encoded[name]=items

    def collate(items):
        batch=tokenizer.pad([{k:v for k,v in item.items() if k!='labels'} for item in items],padding=True,return_tensors='pt')
        batch['labels']=torch.tensor([item['labels'] for item in items])
        return batch

    def evaluate(name):
        model.eval();predictions=[]
        with torch.inference_mode():
            for start in range(0,len(encoded[name]),4):
                batch=collate(encoded[name][start:start+4]);scores=model(**batch).logits.softmax(-1)
                for row,vector in zip(datasets[name][start:start+4],scores):
                    support=float(vector[ids['entailment']]);gold='PASS' if row['nli_label']=='entailment' else 'BLOCK'
                    predictions.append({'id':row.get('id',f'{name}-{len(predictions)}'),
                        'gold':gold,'gold_nli':row['nli_label'],'predicted_nli':str(model.config.id2label[int(vector.argmax())]).lower(),
                        'verdict':'PASS' if support>=.5 else 'BLOCK','pass_probability':support})
        return {'correct':sum(p['gold']==p['verdict'] for p in predictions),'total':len(predictions),
            'nli_correct':sum(p['gold_nli']==p['predicted_nli'] for p in predictions),
            'metrics':classification_metrics([p['gold'] for p in predictions],[p['verdict'] for p in predictions],('PASS','BLOCK')),
            'predictions':predictions}

    probes=[] if args.broader_numeric else json.loads((ROOT/'training_runs/hard_meaning_error_diagnosis_v1/report.json').read_text(encoding='utf-8'))['models']['new_fine_tuned']['results']
    def evaluate_probes():
        model.eval();results=[]
        with torch.inference_mode():
            for probe in probes:
                inputs=tokenizer(probe['context'],probe['claim'],return_tensors='pt')
                support=float(model(**inputs).logits.softmax(-1)[0,ids['entailment']])
                results.append({**{k:probe[k] for k in ['family','condition','context','claim','expected','representation_kind']},
                    'verdict':'PASS' if support>=.5 else 'BLOCK','pass_probability':support})
        return results

    OUT.mkdir()
    report['baseline']={name:evaluate(name) for name in datasets}
    report['baseline_probes']=evaluate_probes()
    def save():
        (OUT/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    save()
    optimizer=torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=1e-5,weight_decay=.01)
    loader=DataLoader(encoded['training'],batch_size=4,shuffle=True,
                      generator=torch.Generator().manual_seed(42),collate_fn=collate)
    iterator=iter(loader);loss_total=0
    checks={24,48} if args.broader_numeric else {12,24,48,72,96}
    set_training_mode(model,args.last_layers)
    for step in tqdm(range(1,max_steps+1),desc='Small-set fitting (in memory only)',unit='step',dynamic_ncols=True):
        try:batch=next(iterator)
        except StopIteration:iterator=iter(loader);batch=next(iterator)
        optimizer.zero_grad(set_to_none=True);loss=model(**batch).loss
        if not torch.isfinite(loss):raise ValueError('Non-finite diagnostic loss')
        loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1);optimizer.step()
        loss_total+=float(loss.detach());report['optimizer_steps']=step
        if step not in checks:continue
        current={name:evaluate(name) for name in ['training','regression_guard']}
        regressions=[after['id'] for before,after in zip(report['baseline']['regression_guard']['predictions'],current['regression_guard']['predictions'])
                     if before['gold']==before['verdict'] and after['gold']!=after['verdict']]
        record={'step':step,'mean_training_loss':loss_total/step,**current,
                'guard_regressions':regressions,'probes':evaluate_probes()}
        report['checks'].append(record);save()
        print(f"Step {step}: training binary {current['training']['correct']}/{len(datasets['training'])}; NLI {current['training']['nli_correct']}/{len(datasets['training'])}; guard {current['regression_guard']['correct']}/{len(datasets['regression_guard'])}; lost guard decisions {len(regressions)}",flush=True)
        if current['training']['correct']==len(datasets['training']) and current['training']['nli_correct']==len(datasets['training']):
            report['stop_reason']='All focused training pairs fitted at a predeclared measurement point.';break
        if len(regressions)>=5:
            report['stop_reason']='Stopped after five or more baseline-correct guard decisions regressed.';break
        set_training_mode(model,args.last_layers)
    report.setdefault('stop_reason',f'Reached fixed {max_steps}-step diagnostic limit.')
    report['final_development_validation']=evaluate('development_validation')
    report['source_sha256_after']=sha(SOURCE/'model.safetensors')
    assert report['source_sha256_after']==source_hash
    report['saved_model_weights']=False
    save()
    last=report['checks'][-1]
    lines=['# Small-set fitting diagnosis','',report['note'],'',
        '| Step | Training binary correct | Training NLI correct | Guard correct | Lost baseline-correct guard decisions |',
        '|---|---:|---:|---:|---:|']
    train_size=len(datasets['training']);guard_size=len(datasets['regression_guard']);validation_size=len(datasets['development_validation'])
    b=report['baseline'];lines.append(f"| 0 | {b['training']['correct']}/{train_size} | {b['training']['nli_correct']}/{train_size} | {b['regression_guard']['correct']}/{guard_size} | 0 |")
    for c in report['checks']:
        lines.append(f"| {c['step']} | {c['training']['correct']}/{train_size} | {c['training']['nli_correct']}/{train_size} | {c['regression_guard']['correct']}/{guard_size} | {len(c['guard_regressions'])} |")
    lines+=['',report['stop_reason'],'',
        f"Known {validation_size}-case development validation: {b['development_validation']['correct']}/{validation_size} before; {report['final_development_validation']['correct']}/{validation_size} after.",
        'Source checkpoint hash unchanged. No trained weights saved; Docker/demo untouched.']
    (OUT/'summary.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('\n'.join(lines),flush=True)
    del optimizer,model;gc.collect()


if __name__=='__main__':main()
