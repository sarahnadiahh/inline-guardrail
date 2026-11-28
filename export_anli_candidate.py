"""Export the retained ANLI candidate and measure INT8 changes without deployment."""
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from compare_verifiers import metrics

ROOT = Path(__file__).resolve().parent
RUN = ROOT / 'training_runs/anli_r1_4500_run2'
SOURCE = RUN / 'candidate_epoch_1'
OUT = RUN / 'onnx_export'
THRESHOLD = .55  # Previously chosen on validation; never retune on test results.
COMPARISONS = [('anli_test', 'anli_test_comparison.json'),
               ('interfaces', 'interfaces_diagnostic_comparison.json'),
               ('prototyping', 'prototyping_diagnostic_comparison.json')]


def main():
    if OUT.exists() and any(OUT.iterdir()):
        raise RuntimeError('Export folder is not empty; preserve the previous export.')
    torch.set_num_threads(2)
    tokenizer = AutoTokenizer.from_pretrained(SOURCE, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        SOURCE, local_files_only=True, attn_implementation='eager').eval()
    assert model.config.id2label == {0: 'contradiction', 1: 'entailment', 2: 'neutral'}
    OUT.mkdir(parents=True, exist_ok=True)
    fp32 = OUT / 'candidate_fp32.onnx'
    int8 = OUT / 'candidate_int8.onnx'
    sample = tokenizer('The museum opens on Mondays.', 'The museum is open on Mondays.', return_tensors='pt')
    print('Exporting variable-length FP32 ONNX...', flush=True)
    torch.onnx.export(model, (sample['input_ids'], sample['attention_mask']), str(fp32),
                      input_names=['input_ids', 'attention_mask'], output_names=['logits'],
                      dynamic_axes={'input_ids': {0: 'batch', 1: 'sequence'},
                                    'attention_mask': {0: 'batch', 1: 'sequence'}, 'logits': {0: 'batch'}},
                      opset_version=17, dynamo=False, external_data=False)
    onnx.checker.check_model(str(fp32))
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(str(fp32), sess_options=options, providers=['CPUExecutionProvider'])
    parity = []
    for length in (16, 64, 128, 512):
        encoded = tokenizer('museum ' * 600, 'The museum is open.', max_length=length,
                            padding='max_length', truncation='only_first', return_tensors='pt')
        with torch.inference_mode():
            expected = model(**encoded).logits.numpy()
        actual = session.run(None, {k: v.numpy() for k, v in encoded.items() if k in ('input_ids', 'attention_mask')})[0]
        assert actual.shape == (1, 3) and np.isfinite(actual).all()
        np.testing.assert_allclose(actual, expected, atol=1e-4, rtol=1e-4)
        parity.append({'tokens': length, 'maximum_logit_error': float(np.abs(actual - expected).max())})
    del session, model
    print('FP32 parity passed. Quantizing INT8...', flush=True)
    quantize_dynamic(str(fp32), str(int8), weight_type=QuantType.QInt8, op_types_to_quantize=['MatMul', 'Gemm'])
    onnx.checker.check_model(str(int8))
    session = ort.InferenceSession(str(int8), sess_options=options, providers=['CPUExecutionProvider'])
    for length in (16, 64, 128, 512):
        encoded = tokenizer('museum ' * 600, 'The museum is open.', max_length=length,
                            padding='max_length', truncation='only_first', return_tensors='np')
        actual = session.run(None, {k: encoded[k] for k in ('input_ids', 'attention_mask')})[0]
        assert actual.shape == (1, 3) and np.isfinite(actual).all()
    tokenizer.save_pretrained(OUT)
    report = {'checkpoint': str(SOURCE), 'threshold': THRESHOLD, 'fp32_export_parity': parity,
              'label_order': ['contradiction', 'entailment', 'neutral'],
              'note': 'Fixed prior validation threshold. Sequential local timing includes tokenization; not an HTTP load/P99 benchmark. Diagnostic slide decks were used during development.',
              'datasets': {}}
    for name, filename in COMPARISONS:
        previous = json.loads((RUN / filename).read_text(encoding='utf-8'))
        assert previous['model_thresholds']['fine-tuned-calibrated'] == THRESHOLD
        rows = previous['results']
        warm = tokenizer(rows[0]['context'], rows[0]['response'], return_tensors='np')
        for _ in range(3):
            session.run(None, {k: warm[k] for k in ('input_ids', 'attention_mask')})
        scores, timings, changes, results = [], [], [], []
        for index, row in enumerate(rows):
            started = time.perf_counter()
            inputs = tokenizer(row['context'], row['response'], truncation=False, return_tensors='np')
            assert inputs['input_ids'].shape[1] <= 512
            logits = session.run(None, {k: inputs[k] for k in ('input_ids', 'attention_mask')})[0][0]
            probs = np.exp(logits - logits.max()); probs /= probs.sum()
            probability = float(probs[1])
            timings.append((time.perf_counter() - started) * 1000)
            scores.append(probability)
            old = row['models']['fine-tuned-calibrated']
            verdict = 'PASS' if probability >= THRESHOLD else 'BLOCK'
            if verdict != old['verdict']:
                changes.append({'index': index, 'response': row['response'], 'gold': row['label'],
                                'fp32': old, 'int8_probability': probability, 'int8_verdict': verdict})
            results.append({'index': index, 'pass_probability': probability, 'verdict': verdict})
            if (index + 1) % 50 == 0:
                print(f'{name}: {index + 1}/{len(rows)}', flush=True)
        report['datasets'][name] = {'examples': len(rows), 'dataset_sha256': previous['dataset_sha256'],
            'fp32_metrics': previous['metrics']['fine-tuned-calibrated'],
            'onnx_baseline_name': previous.get('onnx_name', 'nli-fast'),
            'onnx_baseline_metrics': previous['metrics'][previous.get('onnx_name', 'nli-fast')],
            'int8_metrics': metrics(rows, scores, THRESHOLD),
            'changed_verdicts': changes, 'results': results,
            'timing_ms': {'median': float(np.median(timings)), 'p95': float(np.percentile(timings, 95)),
                          'p99': float(np.percentile(timings, 99))}}
        print(name, 'INT8 F1:', report['datasets'][name]['int8_metrics']['macro_f1'],
              'changed verdicts:', len(changes), flush=True)
    report['int8_sha256'] = hashlib.sha256(int8.read_bytes()).hexdigest()
    report['int8_bytes'] = int8.stat().st_size
    (OUT / 'verification.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    # Remove only the intermediate created by this run after verification succeeds.
    fp32.unlink()
    print(f'Export verified; FP32 intermediate removed. Report: {OUT / "verification.json"}', flush=True)


if __name__ == '__main__':
    main()
