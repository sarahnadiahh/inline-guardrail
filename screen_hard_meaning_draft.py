"""Screen draft training candidates; disagreement is not an adjudicated error."""
import json
import argparse
from pathlib import Path

ROOT=Path(__file__).resolve().parent
DATA=ROOT/'training_data/hard_meaning_training_draft_v1'
OUT=ROOT/'training_runs/hard_meaning_training_screen_v1'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=DATA)
    parser.add_argument('--output',type=Path,default=OUT)
    args=parser.parse_args()
    print('Loading local inference libraries; no training or network downloads.',flush=True)
    import torch
    from transformers import AutoTokenizer,AutoModelForSequenceClassification
    if args.output.exists():raise ValueError('Preserve completed screening.')
    rows=[json.loads(s) for s in (args.data/'draft.jsonl').read_text(encoding='utf-8').splitlines() if s.strip()]
    torch.set_num_threads(2)
    source='cross-encoder/nli-deberta-v3-small'
    tokenizer=AutoTokenizer.from_pretrained(source,local_files_only=True)
    model=AutoModelForSequenceClassification.from_pretrained(source,local_files_only=True).eval()
    ids={str(v).lower():int(k) for k,v in model.config.id2label.items()}
    if set(ids)!={'entailment','contradiction','neutral'}:raise ValueError('Unexpected class mapping')
    results=[]
    for start in range(0,len(rows),4):
        batch=rows[start:start+4]
        inputs=tokenizer([r['context'] for r in batch],[r['response'] for r in batch],
            padding=True,truncation=False,return_tensors='pt')
        if inputs['input_ids'].shape[1]>512:raise ValueError('Pair exceeds 512 tokens')
        with torch.inference_mode():scores=torch.softmax(model(**inputs).logits,dim=-1)
        for row,vector in zip(batch,scores):
            support=float(vector[ids['entailment']]);expected='PASS' if row['nli_label']=='entailment' else 'BLOCK'
            verdict='PASS' if support>=.5 else 'BLOCK'
            results.append({**row,'draft_expected':expected,'baseline_verdict':verdict,
                'pass_probability':support,'nli_scores':{label:float(vector[i]) for label,i in ids.items()},
                'binary_disagreement_with_draft':verdict!=expected})
        print(f'Screened {len(results)}/{len(rows)} candidates.',flush=True)
    args.output.mkdir(parents=True)
    report={'source':source,'note':'Assistant-authored labels are unconfirmed. Disagreements are review candidates, not proven baseline errors. All 24 examples remain in the review CSV, including correctly predicted controls. No validation/test selection, training, or serving changes.',
        'examples':len(results),'draft_binary_disagreements':sum(r['binary_disagreement_with_draft'] for r in results),
        'results':results}
    (args.output/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print('Disagreements with draft labels:',report['draft_binary_disagreements'],'of',len(results),flush=True)


if __name__=='__main__':main()
