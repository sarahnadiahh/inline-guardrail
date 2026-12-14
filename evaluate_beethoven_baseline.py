"""Record fixed pre-training development scores; never loads reserved test text."""
import gc
import argparse
import json
from pathlib import Path

from compare_hard_meaning_pilot import sha

ROOT = Path(__file__).resolve().parent
DATA = ROOT/'training_data/beethoven_validation_draft_v1/reviewed.jsonl'
OUT = ROOT/'training_runs/beethoven_baseline_v1'


def main():
    global DATA, OUT
    parser=argparse.ArgumentParser()
    parser.add_argument('--data',type=Path,default=DATA)
    parser.add_argument('--output',type=Path,default=OUT)
    parser.add_argument('--posthoc-context-revision',action='store_true')
    parser.add_argument('--expected-examples',type=int,default=24)
    parser.add_argument('--title',default='Beethoven pre-training development baseline')
    args=parser.parse_args()
    DATA=args.data.resolve(); OUT=args.output.resolve()
    if OUT.exists():
        raise ValueError('Preserve the existing baseline report.')
    print('Loading local evaluation libraries...', flush=True)
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    from huggingface_hub import try_to_load_from_cache
    from train_nli import read_examples, classification_metrics
    torch.set_num_threads(2)
    rows = read_examples(DATA)
    if args.expected_examples<=0 or len(rows)!=args.expected_examples or any(r.get('human_reviewed') is not True or r.get('extraction_ok') is not True for r in rows):
        raise ValueError(f'Expected {args.expected_examples} confirmed validation cases.')
    report = dict(data_sha256=sha(DATA), backend='PyTorch FP32 CPU', threads=2,
                  batch_size=4, threshold=0.5, max_tokens=512, truncation=False,
                  note='Small document-separated development validation, not independent final-test evidence. No training, threshold tuning, reserved test access, or deployment changes.', models={})
    if args.posthoc_context_revision:
        report['note'] += ' Evidence was revised after examining earlier failures. Any gain over v1 is a post-hoc context-preparation result, not a fine-tuning gain or fresh test accuracy.'
        report['context_revision_manifest_sha256']=sha(DATA.with_name('manifest.json'))
    for name, source in [('baseline', 'cross-encoder/nli-deberta-v3-small'),
                         ('current_fine_tuned', 'training_runs/deberta_hard_meaning_pilot_run1/model')]:
        print(f'Loading {name} from local files...', flush=True)
        tokenizer=AutoTokenizer.from_pretrained(source, local_files_only=True)
        model=AutoModelForSequenceClassification.from_pretrained(source, local_files_only=True).eval()
        ids={str(v).lower():int(k) for k,v in model.config.id2label.items()}
        if set(ids)!={'contradiction','entailment','neutral'}:
            raise ValueError('Unexpected NLI class mapping.')
        weight=ROOT/source/'model.safetensors'
        if not weight.is_file():
            cached=try_to_load_from_cache(source,'model.safetensors')
            if not isinstance(cached,str): raise ValueError('Cannot identify baseline weights.')
            weight=Path(cached)
        predictions=[]
        for start in range(0,len(rows),4):
            batch=rows[start:start+4]
            inputs=tokenizer([r['context'] for r in batch],[r['response'] for r in batch],
                             padding=True,truncation=False,return_tensors='pt')
            if inputs['input_ids'].shape[1]>512: raise ValueError('Overlength input; no silent truncation.')
            with torch.inference_mode(): probabilities=model(**inputs).logits.softmax(-1)
            for row,vector in zip(batch,probabilities):
                support=float(vector[ids['entailment']])
                predictions.append(dict(id=row['id'],page=row['page'],category=row.get('category',row.get('binding_family','unspecified')),
                    context=row['context'],claim=row['response'],nli_label=row['nli_label'],
                    gold='PASS' if row['nli_label']=='entailment' else 'BLOCK',
                    verdict='PASS' if support>=.5 else 'BLOCK',pass_probability=support,
                    probabilities={label:float(vector[index]) for label,index in ids.items()}))
            print(f'{name}: {len(predictions)}/{len(rows)}',flush=True)
        errors=[p for p in predictions if p['gold']!=p['verdict']]
        report['models'][name]=dict(source=source,weights_sha256=sha(weight),class_mapping=ids,
            correct=len(rows)-len(errors),total=len(rows),false_pass=sum(p['gold']=='BLOCK' for p in errors),
            false_block=sum(p['gold']=='PASS' for p in errors),
            metrics=classification_metrics([p['gold'] for p in predictions],[p['verdict'] for p in predictions],('PASS','BLOCK')),
            predictions=predictions)
        del model,tokenizer
        gc.collect()
    old=report['models']['baseline']['predictions']; new=report['models']['current_fine_tuned']['predictions']
    report['paired_changes']=dict(
        gains=[b['id'] for a,b in zip(old,new) if a['verdict']!=a['gold'] and b['verdict']==b['gold']],
        regressions=[b['id'] for a,b in zip(old,new) if a['verdict']==a['gold'] and b['verdict']!=b['gold']])
    OUT.mkdir(parents=True)
    (OUT/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    lines=['# '+args.title,'',report['note'],'',
           '| Model | Correct | Macro-F1 | False PASS | False BLOCK |',
           '|---|---:|---:|---:|---:|']
    for name,r in report['models'].items():
        lines.append(f"| {name} | {r['correct']}/{r['total']} | {r['metrics']['macro_f1']:.4f} | {r['false_pass']} | {r['false_block']} |")
    (OUT/'summary.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('\n'.join(lines),flush=True)


if __name__=='__main__':
    main()
