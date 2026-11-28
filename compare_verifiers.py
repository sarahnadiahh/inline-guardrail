"""Compare identical labeled pairs using nli-fast and an unexported NLI checkpoint."""
import argparse
import gc
import hashlib
import json
from pathlib import Path

from train_nli import classification_metrics

ROOT = Path(__file__).resolve().parent


def load_pairs(path):
    rows = []
    for number, line in enumerate(path.read_text(encoding='utf-8-sig').splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        label = row.get('nli_label', row.get('label'))
        if label in ('entailment', 'contradiction', 'neutral'):
            label = 0 if label == 'entailment' else 1
        if label not in (0, 1) or any(not isinstance(row.get(k), str) or not row[k].strip() for k in ('context', 'response')):
            raise ValueError(f'Row {number}: expected context, response and label (0=PASS, 1=BLOCK), or an nli_label.')
        rows.append({**row, 'label': label})
    if not rows:
        raise ValueError('No labeled examples found.')
    return rows


def metrics(rows, predictions, threshold=.5):
    if not 0 <= threshold <= 1:
        raise ValueError('Threshold must be between 0 and 1.')
    if len(rows) != len(predictions):
        raise ValueError('Prediction count does not match example count.')
    gold = ['PASS' if row['label'] == 0 else 'BLOCK' for row in rows]
    predicted = ['PASS' if probability >= threshold else 'BLOCK' for probability in predictions]
    return {**classification_metrics(gold, predicted, ('PASS', 'BLOCK')),
            'false_pass': sum(a == 'BLOCK' and b == 'PASS' for a, b in zip(gold, predicted)),
            'false_block': sum(a == 'PASS' and b == 'BLOCK' for a, b in zip(gold, predicted))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT / 'training_data/anli_r1/test.jsonl')
    parser.add_argument('--fine-tuned', type=Path, default=ROOT / 'training_runs/anli_r1_run1/model')
    parser.add_argument('--onnx', type=Path, default=ROOT / 'guardrail_nli_dynamic_int8.onnx')
    parser.add_argument('--onnx-name', default='nli-fast', help='Report label for the supplied ONNX artifact')
    parser.add_argument('--onnx-threshold', type=float, default=.5)
    parser.add_argument('--output', type=Path, default=ROOT / 'training_runs/anli_r1_run1/comparison.json')
    parser.add_argument('--include-fp32-baseline', action='store_true', help='Also compare the original model before quantization')
    parser.add_argument('--reference-checkpoint', type=Path, help='Optional second local NLI checkpoint to compare')
    parser.add_argument('--candidate-threshold', type=float, help='Also report the candidate at a previously selected validation threshold')
    args = parser.parse_args()
    if not 0 <= args.onnx_threshold <= 1:
        parser.error('onnx-threshold must be between 0 and 1')
    if args.onnx_name in ('fine-tuned-fp32', 'fine-tuned-calibrated', 'reference-checkpoint', 'pretrained-fp32'):
        parser.error('onnx-name conflicts with a PyTorch report label')
    if args.candidate_threshold is not None and not 0 <= args.candidate_threshold <= 1:
        parser.error('candidate-threshold must be between 0 and 1')
    rows = load_pairs(args.data)
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    import numpy as np
    import onnxruntime as ort
    import torch
    torch.set_num_threads(2)
    predictions = {}
    tokenizer = AutoTokenizer.from_pretrained(ROOT / 'guardrail_model', local_files_only=True)
    options = ort.SessionOptions(); options.intra_op_num_threads = 2
    session = ort.InferenceSession(str(args.onnx), options, providers=['CPUExecutionProvider'])
    fixed_length = session.get_inputs()[0].shape[1]
    def inputs_for(tokenizer, row, tensor_type, padding=False):
        encoded = tokenizer(row['context'], row['response'], truncation=False)
        if len(encoded['input_ids']) > 512:
            raise ValueError('A pair exceeds 512 tokens. Use the same shorter evidence passage for every model.')
        return tokenizer(row['context'], row['response'], padding=padding, max_length=512,
                         truncation=False, return_tensors=tensor_type)
    def progress(name, index):
        if index == 0 or (index + 1) % 50 == 0 or index + 1 == len(rows):
            print(f'{name}: {index + 1}/{len(rows)}', flush=True)
    probabilities = []
    for index, row in enumerate(rows):
        inputs = inputs_for(tokenizer, row, 'np', 'max_length' if isinstance(fixed_length, int) else False)
        logits = session.run(None, {item.name: inputs[item.name] for item in session.get_inputs()})[0][0]
        if len(logits) != 3:
            raise ValueError('Expected original three-class NLI ONNX model.')
        scores = np.exp(logits - logits.max()); scores /= scores.sum()
        probabilities.append(float(scores[1]))
        progress(args.onnx_name, index)
    predictions[args.onnx_name] = probabilities
    del session; gc.collect()
    sources = [('fine-tuned-fp32', args.fine_tuned)]
    if args.reference_checkpoint:
        sources.insert(0, ('reference-checkpoint', args.reference_checkpoint))
    if args.include_fp32_baseline:
        sources.insert(0, ('pretrained-fp32', 'cross-encoder/nli-distilroberta-base'))
    for name, source in sources:
        tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
        model = AutoModelForSequenceClassification.from_pretrained(source, local_files_only=True).eval()
        labels = {value.lower(): int(key) for key, value in model.config.id2label.items()}
        if set(labels) != {'entailment', 'contradiction', 'neutral'}:
            raise ValueError('Expected explicit three-class NLI label mapping.')
        probabilities = []
        with torch.no_grad():
            for index, row in enumerate(rows):
                inputs = inputs_for(tokenizer, row, 'pt')
                scores = model(**inputs).logits.softmax(-1)[0]
                probabilities.append(float(scores[labels['entailment']]))
                progress(name, index)
        predictions[name] = probabilities
        del model; gc.collect()
    thresholds = {name: .5 for name in predictions}
    thresholds[args.onnx_name] = args.onnx_threshold
    if args.candidate_threshold is not None:
        predictions['fine-tuned-calibrated'] = predictions['fine-tuned-fp32']
        thresholds['fine-tuned-calibrated'] = args.candidate_threshold
    summary = {name: metrics(rows, scores, thresholds[name]) for name, scores in predictions.items()}
    report = {'dataset': str(args.data), 'dataset_sha256': hashlib.sha256(args.data.read_bytes()).hexdigest(),
              'examples': len(rows), 'threshold': .5, 'model_thresholds': thresholds, 'fine_tuned': str(args.fine_tuned),
              'reference_checkpoint': str(args.reference_checkpoint) if args.reference_checkpoint else None,
              'nli_fast_onnx': str(args.onnx), 'metrics': summary,
              'onnx_name': args.onnx_name,
              'note': 'Same exact pairs. Thresholds are explicit per model; calibrated candidate is optional. Fine-tuned model is FP32, nli-fast is INT8. Validation results are development evidence, not an independent final test.',
              'results': [{**row, 'models': {name: {'pass_probability': scores[index],
                           'threshold': thresholds[name],
                           'verdict': 'PASS' if scores[index] >= thresholds[name] else 'BLOCK',
                           'correct': (0 if scores[index] >= thresholds[name] else 1) == row['label']}
                         for name, scores in predictions.items()}} for index, row in enumerate(rows)]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print('\nModel                 Macro-F1   False PASS   False BLOCK', flush=True)
    for name, result in summary.items():
        print(f'{name:22} {result["macro_f1"]:.4f}     {result["false_pass"]:5}        {result["false_block"]:5}')
    print(f'Full report: {args.output}', flush=True)


if __name__ == '__main__':
    main()
