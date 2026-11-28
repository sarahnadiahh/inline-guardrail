"""Compare warm CPU inference by input length, without tokenization or HTTP load."""
import gc
import json
from pathlib import Path
import time

import numpy as np
import onnxruntime as ort
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


def main():
    root=Path(__file__).resolve().parent/'training_runs/deberta_voice_run1'
    report_path=root/'optimized/verification.json'
    report=json.loads(report_path.read_text(encoding='utf-8'))
    if 'length_benchmark' in report:raise ValueError('Length benchmark already recorded')
    torch.set_num_threads(2)
    tokenizer=AutoTokenizer.from_pretrained(root/'model',local_files_only=True)
    result={'threads':2,'warmups':3,'repetitions':10,'includes_tokenization':False,
            'http_load_test':False,'backends':{}}
    for backend in ('pytorch_fp32','onnx_fp32'):
        if backend=='pytorch_fp32':
            model=AutoModelForSequenceClassification.from_pretrained(root/'model',local_files_only=True).eval()
        else:
            options=ort.SessionOptions();options.intra_op_num_threads=2
            session=ort.InferenceSession(str(root/'optimized/deberta_fp32.onnx'),sess_options=options,providers=['CPUExecutionProvider'])
        measurements=[]
        with torch.inference_mode():
            for length in (32,128,512):
                encoded=tokenizer('museum '*600,'The museum is open.',max_length=length,
                                  padding='max_length',truncation='only_first',return_tensors='pt')
                if backend=='onnx_fp32':
                    inputs={item.name:encoded[item.name].numpy() for item in session.get_inputs()}
                    predict=lambda:session.run(None,inputs)
                else:predict=lambda:model(**encoded).logits
                for _ in range(3):predict()
                values=[]
                for _ in range(10):
                    start=time.perf_counter();predict();values.append((time.perf_counter()-start)*1000)
                measurements.append({'tokens':length,'median_ms':float(np.median(values)),
                                     'p95_ms':float(np.percentile(values,95))})
                print(backend,measurements[-1],flush=True)
        result['backends'][backend]=measurements
        del predict
        if backend=='pytorch_fp32':del model
        else:del session
        gc.collect()
    report=json.loads(report_path.read_text(encoding='utf-8'))
    report['length_benchmark']=result
    report_path.write_text(json.dumps(report,indent=2),encoding='utf-8')


if __name__=='__main__':main()
