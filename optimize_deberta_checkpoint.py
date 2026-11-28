"""Export selected DeBERTa, verify dynamic shapes, and compare FP32/INT8 on CPU.

Only existing development sets are scored; no model or threshold is retrained.
"""
import gc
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

from compare_verifiers import load_pairs, metrics
from onnx_graph_order import order_graph

ROOT=Path(__file__).resolve().parent
RUN=ROOT/'training_runs/deberta_voice_run1'
SOURCE=RUN/'model'
OUT=RUN/'optimized'
THRESHOLD=.5
FILES={
    'validation':ROOT/'training_data/deberta_voice_mix/validation.jsonl',
    'paraphrase_guard':ROOT/'training_data/deberta_voice_mix/paraphrase_validation.jsonl',
    'diagnostics':ROOT/'training_runs/deberta_wanli_run1/combined_diagnostics.jsonl',
}


def fingerprint(path):
    digest=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):digest.update(chunk)
    return digest.hexdigest()


def probabilities(logits):
    scores=np.exp(logits-np.max(logits))
    return scores/scores.sum()


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    provenance={'checkpoint':str(SOURCE),'weights_sha256':fingerprint(SOURCE/'model.safetensors'),
                'threshold':THRESHOLD,'threads':2,
                'acceptance':'Keep all baseline-correct guard decisions; validation F1 must not decrease and false PASS must not increase. Select fastest passing backend. No test/HANS tuning.',
                'datasets':{name:{'path':str(path),'sha256':fingerprint(path)} for name,path in FILES.items()}}
    plan=OUT/'plan.json'
    if plan.exists():
        if json.loads(plan.read_text(encoding='utf-8'))!=provenance:
            raise RuntimeError('Existing export belongs to different weights/settings/data')
    else:plan.write_text(json.dumps(provenance,indent=2),encoding='utf-8')
    if (OUT/'verification.json').exists():raise RuntimeError('Benchmark already complete; preserve its report')
    torch.set_num_threads(2)
    tokenizer=AutoTokenizer.from_pretrained(SOURCE,local_files_only=True)
    model=AutoModelForSequenceClassification.from_pretrained(SOURCE,local_files_only=True).eval()
    assert model.config.id2label=={0:'contradiction',1:'entailment',2:'neutral'}
    assert model.config.type_vocab_size==0
    data={name:load_pairs(path) for name,path in FILES.items()}
    fp32=OUT/'deberta_fp32.onnx'; int8=OUT/'deberta_int8.onnx'
    if not fp32.exists():
        print('Exporting selected checkpoint to variable-length ONNX FP32...',flush=True)
        sample=tokenizer('The museum is open on Mondays.','The museum opens on Mondays.',return_tensors='pt')
        partial=OUT/'export_partial.onnx'
        torch.onnx.export(model,(sample['input_ids'],sample['attention_mask']),str(partial),
                          input_names=['input_ids','attention_mask'],output_names=['logits'],
                          dynamic_axes={'input_ids':{0:'batch',1:'sequence'},
                                        'attention_mask':{0:'batch',1:'sequence'},'logits':{0:'batch'}},
                          opset_version=17,dynamo=False,external_data=False)
        onnx.checker.check_model(str(partial));partial.replace(fp32)
    options=ort.SessionOptions();options.intra_op_num_threads=2
    options.graph_optimization_level=ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session=ort.InferenceSession(str(fp32),sess_options=options,providers=['CPUExecutionProvider'])
    def ort_inputs(encoded):return {item.name:encoded[item.name] for item in session.get_inputs()}
    parity=[]
    cases=[]
    for length in (16,64,128,512):
        cases.append(tokenizer('museum '*600,'The museum is open.',max_length=length,
                               padding='max_length',truncation='only_first',return_tensors='pt'))
    cases.append(tokenizer(['A short source.','A longer source. '*12],
                           ['A short claim.','A longer claim.'],padding=True,return_tensors='pt'))
    with torch.inference_mode():
        for encoded in cases:
            expected=model(**encoded).logits.numpy()
            actual=session.run(None,ort_inputs({k:v.numpy() for k,v in encoded.items()}))[0]
            np.testing.assert_allclose(actual,expected,atol=2e-4,rtol=1e-4)
            parity.append({'shape':list(encoded['input_ids'].shape),
                           'maximum_logit_error':float(np.abs(actual-expected).max())})
    del session;gc.collect()
    print('ONNX FP32 logits match PyTorch across tested lengths and a padded batch.',flush=True)
    report={**provenance,'parity':parity,'backends':{},
            'quantization':{'weight_type':'QInt8','per_channel':True,'operators':['MatMul','Gemm'],
                            'graph_order':'Includes lexical dependencies captured by conditional subgraphs'},
            'note':'Sequential warm CPU measurements include tokenization. Not HTTP load or production P99. Development diagnostics informed this project; not independent final accuracy evidence.'}
    def evaluate(backend,predict):
        results={}
        for name,rows in data.items():
            for _ in range(3):predict(rows[0])
            scores=[];durations=[]
            for index,row in enumerate(rows):
                start=time.perf_counter();probability=predict(row)
                durations.append((time.perf_counter()-start)*1000);scores.append(probability)
                if (index+1)%100==0:print(f'{backend} {name}: {index+1}/{len(rows)}',flush=True)
            results[name]={'examples':len(rows),'metrics':metrics(rows,scores,THRESHOLD),
                           'median_ms':float(np.median(durations)),
                           'p95_ms':float(np.percentile(durations,95)),
                           'p99_ms':float(np.percentile(durations,99)),
                           'scores':scores}
            print(backend,name,'F1',results[name]['metrics']['macro_f1'],
                  'median ms',results[name]['median_ms'],flush=True)
        return results
    def predict_pytorch(row):
        encoded=tokenizer(row['context'],row['response'],truncation=False,return_tensors='pt')
        assert encoded['input_ids'].shape[1]<=512
        with torch.inference_mode():return float(model(**encoded).logits.softmax(-1)[0,1])
    report['backends']['pytorch_fp32']=evaluate('pytorch_fp32',predict_pytorch)
    del model;gc.collect()
    if not int8.exists():
        print('Creating per-channel dynamic INT8 candidate...',flush=True)
        partial=OUT/'quantize_partial.onnx'
        quantize_dynamic(str(fp32),str(partial),weight_type=QuantType.QInt8,
                         per_channel=True,op_types_to_quantize=['MatMul','Gemm'])
        quantized=onnx.load(str(partial))
        order_graph(quantized.graph)
        onnx.save(quantized,str(partial));del quantized;gc.collect()
        onnx.checker.check_model(str(partial));partial.replace(int8)
    tokenizer.save_pretrained(OUT)
    for backend,path in [('onnx_fp32',fp32),('onnx_int8',int8)]:
        session=ort.InferenceSession(str(path),sess_options=options,providers=['CPUExecutionProvider'])
        for encoded in cases:
            actual=session.run(None,ort_inputs({k:v.numpy() for k,v in encoded.items()}))[0]
            assert actual.shape==(encoded['input_ids'].shape[0],3) and np.isfinite(actual).all()
        def predict_onnx(row):
            encoded=tokenizer(row['context'],row['response'],truncation=False,return_tensors='np')
            assert encoded['input_ids'].shape[1]<=512
            return float(probabilities(session.run(None,ort_inputs(encoded))[0][0])[1])
        result=evaluate(backend,predict_onnx)
        original=report['backends']['pytorch_fp32']
        for name,dataset in result.items():
            baseline=original[name]['scores']
            current=dataset['scores']
            changes=[i for i,(old,new) in enumerate(zip(baseline,current)) if (old>=THRESHOLD)!=(new>=THRESHOLD)]
            regressions=[i for i in changes if (baseline[i]>=THRESHOLD)==(data[name][i]['label']==0)]
            dataset['changed_indices']=changes;dataset['regressed_indices']=regressions
            dataset['maximum_probability_error']=max(abs(a-b) for a,b in zip(baseline,current))
        reference=original['validation']['metrics'];validation=result['validation']['metrics']
        report['backends'][backend]=result
        eligible=(not result['paraphrase_guard']['regressed_indices']
                  and validation['macro_f1']+1e-8>=reference['macro_f1']
                  and validation['false_pass']<=reference['false_pass'])
        report.setdefault('eligibility',{})[backend]=eligible
        report.setdefault('artifacts',{})[backend]={'path':str(path),'bytes':path.stat().st_size,'sha256':fingerprint(path)}
        del session;gc.collect()
    acceptable=['pytorch_fp32']+[name for name,ok in report['eligibility'].items() if ok]
    selected=min(acceptable,key=lambda name:report['backends'][name]['validation']['median_ms'])
    report['selected_backend']=selected
    report['selection_scope']='Development validation only; does not establish independent final accuracy or API load performance.'
    for backend,artifact in report['artifacts'].items():
        artifact['retained']=True
    if not report['eligibility']['onnx_int8']:
        int8.unlink()
        report['artifacts']['onnx_int8']['retained']=False
        report['artifacts']['onnx_int8']['reason']='Rejected accuracy regression; reproducible from source, metrics and fingerprint retained.'
    (OUT/'verification.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print('Optimization complete. Selected backend:',selected,'Demo unchanged.',flush=True)


if __name__=='__main__':main()
