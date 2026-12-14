"""Benchmark a pretrained alternative on known diagnostics; never change serving."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import time

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from compare_verifiers import load_pairs, metrics

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--allow-download', action='store_true')
    args = parser.parse_args()
    source = 'cross-encoder/nli-deberta-v3-small'
    output = ROOT / 'training_runs/deberta_small_baseline/diagnostics.json'
    if output.exists():
        raise RuntimeError('Preserve the previous benchmark report')
    torch.set_num_threads(2)
    print(f'Loading pretrained alternative: {source} (no training)...', flush=True)
    tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=not args.allow_download)
    model = AutoModelForSequenceClassification.from_pretrained(
        source, local_files_only=not args.allow_download).eval()
    labels = {str(v).lower():int(k) for k,v in model.config.id2label.items()}
    if set(labels) != {'entailment','contradiction','neutral'}:
        raise ValueError('Need explicit three-class semantic labels')
    datasets = {
        'reviewed': ROOT / 'training_runs/wanli_pilot_run1/reviewed_diagnostics.jsonl',
        'known_paraphrases': ROOT / 'training_data/paraphrase_diagnostic/cases.jsonl',
        'wanli_validation': ROOT / 'training_data/wanli_hans_pilot/validation.jsonl',
    }
    report = {'model':source, 'revision':getattr(model.config,'_commit_hash',None),
              'threshold':.5, 'trained_in_this_project':False,
              'note':'Pretrained alternative, fixed .5 threshold. Previously inspected diagnostics and validation only; no independent final-test claim. No training or deployment.',
              'datasets':{}}
    with torch.inference_mode():
        for name, path in datasets.items():
            rows = load_pairs(path)
            scores, results, times = [], [], []
            warm = tokenizer(rows[0]['context'],rows[0]['response'],return_tensors='pt')
            for _ in range(3):model(**warm)
            for i,row in enumerate(rows):
                start = time.perf_counter()
                inputs = tokenizer(row['context'],row['response'],return_tensors='pt',truncation=False)
                assert inputs['input_ids'].shape[1] <= 512
                probability = float(model(**inputs).logits.softmax(-1)[0,labels['entailment']])
                times.append((time.perf_counter()-start)*1000)
                scores.append(probability)
                results.append({**row,'pass_probability':probability,'verdict':'PASS' if probability>=.5 else 'BLOCK'})
                if (i+1)%50==0:print(name,i+1,'/',len(rows),flush=True)
            categories = defaultdict(list)
            for r in results:categories[r.get('category','uncategorized')].append(r)
            report['datasets'][name] = {'examples':len(rows), 'metrics':metrics(rows,scores),
                'median_ms':float(np.median(times)), 'p95_ms':float(np.percentile(times,95)),
                'categories':{c:metrics(rs,[r['pass_probability'] for r in rs]) for c,rs in categories.items()},
                'results':results}
            print(name,report['datasets'][name]['metrics'],flush=True)
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(f'Benchmark complete: {output}. Demo unchanged.',flush=True)


if __name__ == '__main__':
    main()
