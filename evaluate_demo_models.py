"""Frozen, offline challenge evaluation. Never trains, tunes, or changes serving."""
import csv
import argparse
import gc
import hashlib
import json
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'training_runs/frozen_challenge_v1'
DATA = ROOT / 'evaluation/frozen_challenge_v1'

# Three supported paraphrases and three unsupported claims per context.
# Labels describe support from the context, not external truth.
CASES = [
 ('sale_roles', 'Keiko sold her telescope to Bruno for 140 euros.',
  ['Bruno bought the telescope from Keiko for 140 euros.',
   'The telescope was purchased by Bruno from Keiko for one hundred and forty euros.',
   'Keiko was the seller and Bruno was the buyer of the telescope.'],
  [('contradiction', 'Keiko bought the telescope from Bruno in this sale.'),
   ('contradiction', 'Bruno paid Keiko 240 euros for the telescope.'),
   ('neutral', 'Bruno paid for the telescope with a debit card.')]),
 ('loan_roles', 'Farah lent her violin to Matteo for fourteen days.',
  ['Matteo borrowed a violin from Farah for two weeks.',
   'The violin was lent to Matteo by Farah for fourteen days.',
   'Farah was the lender of the violin and Matteo was its borrower.'],
  [('contradiction', 'In this loan, Farah borrowed the violin from Matteo.'),
   ('contradiction', 'The agreed loan lasted twenty-eight days.'),
   ('neutral', 'Matteo collected the violin on a Saturday.')]),
 ('negation', 'The aquarium admits visitors before 5 PM. Visitors are prohibited from entering after 5 PM.',
  ['Visitors cannot enter the aquarium after five in the afternoon.',
   'Entry to the aquarium is permitted before 5 PM.',
   'The aquarium prohibits visitor entry after 5 PM.'],
  [('contradiction', 'Visitors are allowed to enter the aquarium after 5 PM.'),
   ('contradiction', 'Visitors are prohibited from entering the aquarium before 5 PM.'),
   ('neutral', 'The aquarium charges visitors an admission fee of 12 euros.')]),
 ('numerical_comparison', 'The copper rod is 18 centimetres long. The steel rod is 11 centimetres long.',
  ['The steel rod is shorter than the copper rod.',
   'The copper rod measures eighteen centimetres.',
   'The copper rod is seven centimetres longer than the steel rod.'],
  [('contradiction', 'The steel rod is longer than the copper rod.'),
   ('contradiction', 'Both rods have the same length.'),
   ('neutral', 'The copper rod weighs 90 grams.')]),
 ('attribution', 'Helena said the seminar would be remote. Yusuf said it would be in person. The actual format has not been decided.',
  ['According to Yusuf, the seminar would take place in person.',
   'Helena described the seminar as remote.',
   'No decision has been made about the actual seminar format.'],
  [('contradiction', 'According to Helena, the seminar would take place in person.'),
   ('contradiction', 'The actual seminar format has already been decided.'),
   ('neutral', 'Yusuf is the organiser of the seminar.')]),
 ('conditional_scope', 'Every student who completes the safety course receives a certificate. Priya completed the safety course. Tomas did not complete it. No information is given about other ways to obtain a certificate.',
  ['Priya receives a certificate.',
   'Completing the safety course is sufficient for a student to receive a certificate.',
   'Tomas did not finish the safety course.'],
  [('contradiction', 'Priya did not complete the safety course.'),
   ('neutral', 'Tomas receives no certificate.'),
   ('neutral', 'Priya received the highest score on the safety course.')]),
 ('multi_sentence', 'Nora placed a blue folder in locker 6. Afterwards, Ivo moved that folder from locker 6 to locker 9. Nobody moved it again.',
  ['The blue folder is now in locker 9.',
   'Ivo moved the folder that Nora had placed in locker 6.',
   'Nora initially put the blue folder in locker 6.'],
  [('contradiction', 'The blue folder is still in locker 6.'),
   ('contradiction', 'Nora moved the folder from locker 6 to locker 9.'),
   ('neutral', 'Ivo moved the folder because locker 6 was broken.')]),
 ('technical_paraphrase', 'A command-line interface requires users to enter textual commands. A graphical interface presents visual controls. A multimodal interface combines more than one interaction modality.',
  ['Users interact with a command-line interface by typing commands.',
   'Graphical interfaces provide visual controls.',
   'A multimodal interface uses multiple interaction modalities.'],
  [('contradiction', 'A command-line interface does not require textual commands.'),
   ('contradiction', 'A multimodal interface uses exactly one interaction modality.'),
   ('neutral', 'Graphical interfaces are always faster than command-line interfaces.')]),
]


def prepare():
    DATA.mkdir(parents=True, exist_ok=True)
    rows = []
    for category, context, positive, negative in CASES:
        for label, response in [('entailment', p) for p in positive] + negative:
            rows.append(dict(id=f'challenge-{len(rows)+1:03}', category=category,
                             group=category, context=context, response=response,
                             nli_label=label, human_reviewed=False))
    content = ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows)
    path = DATA / 'cases.jsonl'
    if path.exists() and path.read_text(encoding='utf-8') != content:
        raise ValueError('Preserve frozen data: create a new evaluation version for edits.')
    path.write_text(content, encoding='utf-8')
    review = DATA / 'label_review.csv'
    if not review.exists():
        with review.open('w', encoding='utf-8-sig', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]) + ['review_decision', 'notes'])
            writer.writeheader()
            writer.writerows(rows)
    # Detect exact pair/context reuse in project data before calling the set new.
    contexts = {r['context'].strip().casefold() for r in rows}
    overlaps = []
    for folder in ('training_data', 'training_runs'):
        for source in (ROOT / folder).rglob('*.jsonl'):
            try:
                for line in source.read_text(encoding='utf-8-sig').splitlines():
                    item = json.loads(line)
                    if isinstance(item, dict) and str(item.get('context', '')).strip().casefold() in contexts:
                        overlaps.append(str(source.relative_to(ROOT)))
                        break
            except (ValueError, UnicodeError):
                continue
    if overlaps:
        raise ValueError(f'Existing context overlap: {overlaps}')
    return path, rows


def main():
    global OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path)
    parser.add_argument('--output', type=Path, default=OUT)
    parser.add_argument('--dataset-note', help='Required provenance/limitations for a custom dataset')
    parser.add_argument('--deberta-candidate', type=Path,
                        help='Compare pretrained, current, and candidate DeBERTa using the same PyTorch backend')
    args = parser.parse_args()
    if args.data and not args.dataset_note:
        parser.error('--dataset-note is required with --data')
    OUT = args.output
    from collections import defaultdict
    import numpy as np
    import onnxruntime as ort
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    from compare_verifiers import metrics, load_pairs
    if args.data:
        path, rows = args.data, load_pairs(args.data)
    else:
        path, rows = prepare()
    OUT.mkdir(parents=True, exist_ok=True)
    report_path = OUT / 'report.json'
    if report_path.exists():
        raise ValueError('Evaluation already exists; preserve the original report.')
    torch.set_num_threads(2)
    report = dict(dataset_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), examples=len(rows),
                  threshold=.5, threads=2, batch_size=1,
                  note=args.dataset_note or 'Assistant-authored controlled challenge, labels not yet independently reviewed. '
                       'No exact context reuse found in local JSONL data; semantic/template overlap remains possible. '
                       'No threshold tuning. Sequential warm timings include tokenization; not HTTP load P99. '
                       'Each context contributes six correlated examples. Not a representative accuracy estimate.',
                  models={})
    specs = [
        ('nli-fast', 'onnx', ROOT/'guardrail_nli_dynamic_int8.onnx', ROOT/'guardrail_model'),
        ('pretrained-deberta', 'torch', 'cross-encoder/nli-deberta-v3-small', 'cross-encoder/nli-deberta-v3-small'),
        ('finetuned-deberta-onnx', 'onnx', ROOT/'training_runs/deberta_voice_run1/optimized/deberta_fp32.onnx',
         ROOT/'training_runs/deberta_voice_run1/optimized'),
    ]
    if args.deberta_candidate:
        specs = [
            ('pretrained-deberta', 'torch', 'cross-encoder/nli-deberta-v3-small', 'cross-encoder/nli-deberta-v3-small'),
            ('current-deberta', 'torch', ROOT/'training_runs/deberta_voice_run1/model', ROOT/'training_runs/deberta_voice_run1/model'),
            ('candidate-deberta', 'torch', args.deberta_candidate, args.deberta_candidate),
        ]
    for name, backend, source, tok_source in specs:
        print(f'Loading {name}...', flush=True)
        tokenizer = AutoTokenizer.from_pretrained(tok_source, local_files_only=True)
        if backend == 'onnx':
            options = ort.SessionOptions(); options.intra_op_num_threads = 2
            options.inter_op_num_threads = 1
            model = ort.InferenceSession(str(source), options, providers=['CPUExecutionProvider'])
            def predict(row):
                encoded = tokenizer(row['context'], row['response'], return_tensors='np', truncation=False)
                if encoded['input_ids'].shape[1] > 512: raise ValueError('Pair exceeds token limit')
                logits = model.run(None, {i.name:encoded[i.name] for i in model.get_inputs()})[0][0]
                probs = np.exp(logits-logits.max()); probs /= probs.sum()
                return float(probs[1])  # Exported artifacts use contradiction, entailment, neutral.
        else:
            model = AutoModelForSequenceClassification.from_pretrained(source, local_files_only=True).eval()
            labels = {v.lower():int(k) for k,v in model.config.id2label.items()}
            if set(labels) != {'contradiction','entailment','neutral'}: raise ValueError('Invalid NLI mapping')
            def predict(row):
                encoded = tokenizer(row['context'], row['response'], return_tensors='pt', truncation=False)
                if encoded['input_ids'].shape[1] > 512: raise ValueError('Pair exceeds token limit')
                with torch.inference_mode():
                    return float(model(**encoded).logits.softmax(-1)[0,labels['entailment']])
        for _ in range(3): predict(rows[0])
        scores, times, results = [], [], []
        for i, row in enumerate(rows):
            start = time.perf_counter(); probability = predict(row)
            elapsed = (time.perf_counter()-start)*1000
            scores.append(probability); times.append(elapsed)
            results.append({**row, 'label':0 if row['nli_label']=='entailment' else 1,
                            'pass_probability':probability, 'verdict':'PASS' if probability>=.5 else 'BLOCK',
                            'latency_ms':elapsed})
            if (i+1)%12==0 or i+1==len(rows): print(f'{name}: {i+1}/{len(rows)}', flush=True)
        grouped = defaultdict(list)
        for r in results: grouped[r['category']].append(r)
        summary = metrics(results, scores)
        report['models'][name] = dict(source=str(source), backend=backend, metrics=summary,
            median_ms=float(np.median(times)), p95_ms=float(np.percentile(times,95)),
            categories={c:metrics(rs,[r['pass_probability'] for r in rs]) for c,rs in grouped.items()}, results=results)
        print(name, json.dumps(summary), flush=True)
        del model; gc.collect()
    report_path.write_text(json.dumps(report, indent=2), encoding='utf-8')
    lines = ['# Model comparison', '', report['note'], '',
             '| Model | Accuracy | Macro-F1 | BLOCK recall | False PASS | False BLOCK | Median ms | p95 ms |',
             '|---|---:|---:|---:|---:|---:|---:|---:|']
    errors = []
    for name, entry in report['models'].items():
        m = entry['metrics']
        # See classification_metrics schema for per-class recall.
        recall = m['per_class']['BLOCK']['recall']
        lines.append(f"| {name} | {m['accuracy']:.3f} | {m['macro_f1']:.3f} | {recall:.3f} | {m['false_pass']} | {m['false_block']} | {entry['median_ms']:.1f} | {entry['p95_ms']:.1f} |")
        for r in entry['results']:
            if (r['verdict']=='PASS') != (r['label']==0):
                errors.append({'model':name, **r})
    lines += ['', ('All three DeBERTa models use the same PyTorch FP32 backend and fixed threshold.' if args.deberta_candidate else 'The nli-fast comparison changes architecture and backend. The pretrained DeBERTa comparison also changes backend; latency differences do not isolate fine-tuning.'),
              '', 'Review labels before drawing conclusions. Keep this set out of future training if it remains an evaluation set.']
    (OUT/'summary.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    if errors:
        with (OUT/'errors.csv').open('w',encoding='utf-8-sig',newline='') as f:
            fields=list(dict.fromkeys(key for row in errors for key in row))
            writer=csv.DictWriter(f,fieldnames=fields); writer.writeheader(); writer.writerows(errors)
    print(f'Report: {report_path}', flush=True)


if __name__ == '__main__':
    main()
