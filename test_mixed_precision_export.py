"""Explicit experiment (run directly): retain final encoder block/classifier FP32."""
import json
from pathlib import Path
import time

import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from compare_verifiers import load_pairs, metrics

ROOT = Path(__file__).resolve().parent
RUN = ROOT / 'training_runs/wanli_pilot_run1'


def main():
    out = RUN / 'mixed_precision_export'
    if out.exists() and any(out.iterdir()):
        raise RuntimeError('Preserve previous experiment; output folder is not empty.')
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    tokenizer = AutoTokenizer.from_pretrained(RUN / 'model', local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        RUN / 'model', local_files_only=True, attn_implementation='eager').eval()
    assert model.config.id2label == {0:'contradiction',1:'entailment',2:'neutral'}
    sample = tokenizer('The museum is open.', 'The museum is closed.', return_tensors='pt')
    fp32 = out / 'intermediate_fp32.onnx'
    mixed = out / 'candidate_mixed_int8.onnx'
    print('Exporting temporary FP32 graph...', flush=True)
    torch.onnx.export(model, (sample['input_ids'], sample['attention_mask']), str(fp32),
                      input_names=['input_ids','attention_mask'], output_names=['logits'],
                      dynamic_axes={'input_ids':{0:'batch',1:'sequence'},
                                    'attention_mask':{0:'batch',1:'sequence'},'logits':{0:'batch'}},
                      opset_version=17, dynamo=False, external_data=False)
    graph = onnx.load(str(fp32))
    last = model.config.num_hidden_layers - 1
    excluded = [node.name for node in graph.graph.node
                if f'/layer.{last}/' in node.name or '/classifier/' in node.name]
    assert any(f'/layer.{last}/' in name for name in excluded), 'Final block was not identified'
    assert any('/classifier/' in name for name in excluded), 'Classifier was not identified'
    del graph, model
    print('Quantizing with final block and classifier excluded...', flush=True)
    quantize_dynamic(str(fp32), str(mixed), weight_type=QuantType.QInt8,
                     op_types_to_quantize=['MatMul','Gemm'], nodes_to_exclude=excluded)
    onnx.checker.check_model(str(mixed))
    tokenizer.save_pretrained(out)
    options = ort.SessionOptions(); options.intra_op_num_threads = 2
    paths = {'current_int8': RUN / 'onnx_export/candidate_int8.onnx', 'mixed_int8': mixed}
    datasets = {'validation': load_pairs(ROOT / 'training_data/wanli_hans_pilot/validation.jsonl'),
                'known_paraphrases': load_pairs(ROOT / 'training_data/paraphrase_diagnostic/cases.jsonl')}
    report = {'threshold':.6, 'excluded_nodes':excluded, 'datasets':{},
              'note':'One predefined precision experiment. Selection uses validation, not reserved test/HANS. '
                     'Paraphrases are known diagnostics, not independent evidence. Timings include tokenization, not HTTP load.'}
    training = json.loads((RUN / 'report.json').read_text())
    fp32_scores = training['epochs'][0]['validation']['scores']
    assert len(fp32_scores) == len(datasets['validation'])
    report['validation_fp32'] = metrics(datasets['validation'], [r['pass_probability'] for r in fp32_scores], .6)
    for name, path in paths.items():
        session = ort.InferenceSession(str(path), sess_options=options, providers=['CPUExecutionProvider'])
        for length in (16,64,128,512):
            data = tokenizer('museum '*600,'The museum is open.',max_length=length,
                             padding='max_length',truncation='only_first',return_tensors='np')
            output = session.run(None, {k:data[k] for k in ('input_ids','attention_mask')})[0]
            assert output.shape == (1,3) and np.isfinite(output).all()
        for dataset, rows in datasets.items():
            probabilities, latencies = [], []
            warm = tokenizer(rows[0]['context'],rows[0]['response'],return_tensors='np')
            for _ in range(3):session.run(None,{k:warm[k] for k in ('input_ids','attention_mask')})
            for row in rows:
                start = time.perf_counter()
                data = tokenizer(row['context'],row['response'],truncation=False,return_tensors='np')
                assert data['input_ids'].shape[1] <= 512
                logits = session.run(None,{k:data[k] for k in ('input_ids','attention_mask')})[0][0]
                scores = np.exp(logits-logits.max()); scores /= scores.sum()
                probabilities.append(float(scores[1]))
                latencies.append((time.perf_counter()-start)*1000)
            result = {'metrics':metrics(rows, probabilities,.6), 'size_bytes':path.stat().st_size,
                      'median_ms':float(np.median(latencies)), 'p95_ms':float(np.percentile(latencies,95)),
                      'results':[{'response':r['response'],'label':r['label'],'pass_probability':p}
                                 for r,p in zip(rows,probabilities)]}
            report['datasets'].setdefault(dataset,{})[name] = result
            print(name,dataset,'F1',result['metrics']['macro_f1'],
                  'false PASS',result['metrics']['false_pass'],'false BLOCK',result['metrics']['false_block'],flush=True)
        del session
    (out / 'verification.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    fp32.unlink()
    print('Experiment complete; temporary FP32 graph removed. Demo unchanged.',flush=True)


if __name__ == '__main__':
    main()
