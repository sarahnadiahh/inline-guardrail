"""Export frozen candidate to FP32 ONNX and verify parity before local use."""
import gc
import json
from pathlib import Path
import numpy as np
import onnx
import onnxruntime as ort
import torch
from transformers import AutoTokenizer,AutoModelForSequenceClassification
from evaluate_reserved_lecture_transfer import sha

ROOT=Path(__file__).resolve().parent
RUN=ROOT/'training_runs/deberta_anli_replay_retained_run1'
SOURCE=RUN/'candidate_epoch_1'
OUT=RUN/'optimized'


def main():
 protocol=json.loads((ROOT/'training_data/reserved_lecture_test_20261216/protocol.json').read_text())
 if sha(SOURCE/'model.safetensors')!=protocol['candidate_sha256']:raise ValueError('Frozen weights changed.')
 if (OUT/'verification.json').exists():raise ValueError('Preserve completed export.')
 OUT.mkdir(exist_ok=True)
 torch.set_num_threads(2)
 tokenizer=AutoTokenizer.from_pretrained(SOURCE,local_files_only=True)
 model=AutoModelForSequenceClassification.from_pretrained(SOURCE,local_files_only=True).float().eval()
 if model.config.id2label!={0:'contradiction',1:'entailment',2:'neutral'}:raise ValueError('Unexpected class mapping.')
 destination=OUT/'deberta_fp32.onnx'
 partial=OUT/'export_partial.onnx'
 if destination.exists():raise ValueError('Unverified export exists; inspect before rerunning.')
 sample=tokenizer('The museum is open on Mondays.','The museum opens on Mondays.',return_tensors='pt')
 print('Exporting variable-length ONNX FP32; no quantization...',flush=True)
 torch.onnx.export(model,(sample['input_ids'],sample['attention_mask']),str(partial),
  input_names=['input_ids','attention_mask'],output_names=['logits'],
  dynamic_axes={'input_ids':{0:'batch',1:'sequence'},'attention_mask':{0:'batch',1:'sequence'},'logits':{0:'batch'}},
  opset_version=17,dynamo=False,external_data=False)
 onnx.checker.check_model(str(partial));partial.replace(destination)
 options=ort.SessionOptions();options.intra_op_num_threads=2
 session=ort.InferenceSession(str(destination),sess_options=options,providers=['CPUExecutionProvider'])
 names={i.name for i in session.get_inputs()}
 cases=[tokenizer('museum '*600,'The museum is open.',max_length=n,padding='max_length',truncation='only_first',return_tensors='pt') for n in [16,64,128,512]]
 cases.append(tokenizer(['A short source.','A longer source. '*12],['A short claim.','A longer claim.'],padding=True,return_tensors='pt'))
 parity=[]
 with torch.inference_mode():
  for encoded in cases:
   expected=model(**encoded).logits.numpy()
   actual=session.run(None,{k:v.numpy() for k,v in encoded.items() if k in names})[0]
   np.testing.assert_allclose(actual,expected,atol=2e-4,rtol=1e-4)
   parity.append({'shape':list(encoded['input_ids'].shape),'maximum_logit_error':float(np.abs(actual-expected).max())})
 tokenizer.save_pretrained(OUT);model.config.save_pretrained(OUT)
 del model;gc.collect()
 comparisons=[]
 test_report=json.loads((ROOT/'training_runs/reserved_lecture_transfer_20261216/report.json').read_text(encoding='utf-8'))
 test_rows=[json.loads(l) for l in (ROOT/'training_data/reserved_lecture_test_20261216/reviewed.jsonl').read_text(encoding='utf-8').splitlines()]
 train_report=json.loads((RUN/'report.json').read_text())
 guard_rows=[json.loads(l) for l in (ROOT/train_report['arguments']['paraphrase_validation']).read_text(encoding='utf-8').splitlines()]
 for name,rows,scores in [('lecture_test',test_rows,[r['candidate_score'] for r in test_report['results']]),
                         ('development_guard',guard_rows,[r['pass_probability'] for r in train_report['epochs'][-1]['paraphrase_validation']['scores']])]:
  probabilities=[]
  for row in rows:
   encoded=tokenizer(row['context'],row['response'],truncation=False,return_tensors='np')
   if encoded['input_ids'].shape[1]>512:raise ValueError('Overlength parity pair.')
   logits=session.run(None,{k:v for k,v in encoded.items() if k in names})[0][0]
   exp=np.exp(logits-np.max(logits));probabilities.append(float((exp/exp.sum())[1]))
  changes=[i for i,(a,b) in enumerate(zip(scores,probabilities)) if (a>=.5)!=(b>=.5)]
  maximum=max(abs(a-b) for a,b in zip(scores,probabilities))
  if changes or maximum>2e-4:raise ValueError(f'Export parity failed on {name}: {changes}, delta {maximum}')
  comparisons.append({'dataset':name,'pairs':len(rows),'decision_changes':changes,'maximum_probability_error':maximum})
  print(name,'parity verified:',len(rows),'pairs',flush=True)
 report={'checkpoint':str(SOURCE),'weights_sha256':protocol['candidate_sha256'],
  'onnx_sha256':sha(destination),'threshold':.5,'label_order':['contradiction','entailment','neutral'],
  'backend':'ONNX FP32 CPU; dynamic batch/sequence','shape_parity':parity,'prediction_parity':comparisons,
  'experimental':True,'scope':'Conversion parity only; no new accuracy claim. Candidate has known false PASS and ANLI recall trade-off. Local demo switch does not establish production readiness.'}
 (OUT/'verification.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
 print('Verified candidate ONNX:',destination,flush=True)


if __name__=='__main__':main()
