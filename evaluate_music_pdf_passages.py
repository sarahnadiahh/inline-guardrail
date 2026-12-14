"""Offline passage-method comparison on reviewed music development examples."""
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pdf_evidence
from compare_hard_meaning_pilot import sha
from experimental_pdf_passages import boundary_candidates

ROOT=Path(__file__).resolve().parent
DATA=ROOT/'training_data/music_lecture_training_draft_v1/reviewed.jsonl'
OUT=ROOT/'training_runs/music_pdf_passage_comparison_v1'


def main():
    if OUT.exists():raise ValueError('Preserve the previous comparison.')
    rows=[json.loads(s) for s in DATA.read_text(encoding='utf-8').splitlines()]
    if len(rows)!=36 or any(r.get('human_reviewed') is not True for r in rows):raise ValueError('Expected 36 reviewed cases.')
    source_dir=ROOT/'training_data/new_lecture_sources_v1'
    inventory=json.loads((source_dir/'sources.json').read_text(encoding='utf-8'))
    documents={}
    for key in ('chopin','russian'):
        metadata=next(r for r in inventory if r['id']==key)
        documents[metadata['filename']]=json.loads((source_dir/f'{key}_pages.json').read_text(encoding='utf-8'))
    for row in rows:
        if row['filename'] not in documents:raise ValueError('Unexpected document.')
        page=next(p['text'] for p in documents[row['filename']] if p['page']==row['page'])
        if ' '.join(row['context'].split()) not in ' '.join(page.split()):raise ValueError('Reference excerpt not literal.')
    print('Loading current fine-tuned model locally; no training or Gemini calls...',flush=True)
    import torch
    from transformers import AutoTokenizer,AutoModelForSequenceClassification
    torch.set_num_threads(2)
    source=ROOT/'training_runs/deberta_hard_meaning_pilot_run1/model'
    tokenizer=AutoTokenizer.from_pretrained(source,local_files_only=True)
    model=AutoModelForSequenceClassification.from_pretrained(source,local_files_only=True).eval()
    ids={str(v).lower():int(k) for k,v in model.config.id2label.items()}
    if set(ids)!={'contradiction','entailment','neutral'}:raise ValueError('Unexpected class mapping.')
    cache={}
    def validate(context,claim):
        if len(tokenizer(context,claim,truncation=False)['input_ids'])>512:
            from fastapi import HTTPException
            raise HTTPException(400,'Overlength input.')
    class Prediction(dict):
        def model_dump(self):return dict(self)
    def verify(pair):
        key=(pair.context,pair.response)
        if key not in cache:
            validate(*key)
            inputs=tokenizer(*key,truncation=False,return_tensors='pt')
            with torch.inference_mode():probability=float(model(**inputs).logits.softmax(-1)[0,ids['entailment']])
            cache[key]=dict(verdict='PASS' if probability>=.5 else 'BLOCK',pass_probability=probability,block_probability=1-probability)
        return Prediction(cache[key])
    original=pdf_evidence.chunks_for_pages
    providers=dict(original=original,sentence_boundaries=boundary_candidates)
    report=dict(source=str(source.relative_to(ROOT)),weights_sha256=sha(source/'model.safetensors'),
        data_sha256=sha(DATA),threshold=.5,backend='PyTorch FP32 CPU, 2 threads',
        note='Known training-designated music examples used as development diagnostics, not independent test accuracy. The current checkpoint predates addition of these 36 examples; the later rejected music-training weights are not evaluated. Full cached extracted PDFs are searched; top-3 retrieval and existing early-exit verification are unchanged. Boundary passages replace candidate construction; no manual heading annotations are added. No Gemini, training, runtime changes, or reserved Democratization access.',arms={})
    oracles={}
    for i,row in enumerate(rows):
        oracles[row['id']]=verify(SimpleNamespace(context=pdf_evidence.normalize_slide_text(row['context']),response=pdf_evidence.normalize_slide_text(row['response']))).model_dump()
        if (i+1)%12==0:print(f'Focused-evidence diagnostic: {i+1}/36',flush=True)
    for name,provider in providers.items():
        candidates={filename:provider(pages) for filename,pages in documents.items()}
        results=[]
        with patch.object(pdf_evidence,'chunks_for_pages',lambda pages:provider(pages)):
            for i,row in enumerate(rows):
                pages=documents[row['filename']]
                retrieved=pdf_evidence.retrieve(candidates[row['filename']],row['response'],'')
                workflow=pdf_evidence.check_pdf_answer(b'',row['response'],'',verify,SimpleNamespace,validate,
                    pages=pages,structured_claims=[row['response']])
                expected='PASS' if row['nli_label']=='entailment' else 'BLOCK'
                results.append(dict(id=row['id'],filename=row['filename'],claim=row['response'],expected=expected,
                    actual=workflow['verdict'],reference_page=row['page'],retrieved_pages=[r['page'] for r in retrieved],
                    reference_page_retrieved=any(r['page']==row['page'] for r in retrieved),
                    oracle=oracles[row['id']],checks=workflow['checks']))
                if (i+1)%6==0:print(f'{name}: {i+1}/36',flush=True)
        def metrics(rs):
            supported=[r for r in rs if r['expected']=='PASS']
            return dict(correct=sum(r['actual']==r['expected'] for r in rs),total=len(rs),
                false_pass=sum(r['actual']=='PASS' and r['expected']=='BLOCK' for r in rs),
                false_block=sum(r['actual']=='BLOCK' and r['expected']=='PASS' for r in rs),
                focused_evidence_correct=sum(r['oracle']['verdict']==r['expected'] for r in rs),
                supported_reference_page_retrieved=sum(r['reference_page_retrieved'] for r in supported),supported_cases=len(supported))
        report['arms'][name]={**metrics(results),'by_document':{filename:metrics([r for r in results if r['filename']==filename]) for filename in documents},'results':results}
    a=report['arms']['original']['results'];b=report['arms']['sentence_boundaries']['results']
    report['paired_changes']=dict(gains=[y['id'] for x,y in zip(a,b) if x['actual']!=x['expected'] and y['actual']==y['expected']],
        regressions=[y['id'] for x,y in zip(a,b) if x['actual']==x['expected'] and y['actual']!=y['expected']])
    report['unique_inference_pairs']=len(cache)
    OUT.mkdir(parents=True)
    (OUT/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    lines=['# Music PDF passage comparison','',report['note'],'','| Method / document | Correct | False PASS | False BLOCK | Focused evidence correct | Supported reference page retrieved |','|---|---:|---:|---:|---:|---:|']
    for name,result in report['arms'].items():
        for doc,r in [('All 36',result)]+list(result['by_document'].items()):
            lines.append(f"| {name} / {doc} | {r['correct']}/{r['total']} | {r['false_pass']} | {r['false_block']} | {r['focused_evidence_correct']}/{r['total']} | {r['supported_reference_page_retrieved']}/{r['supported_cases']} |")
    lines+=['','Paired changes: '+json.dumps(report['paired_changes']),'','Page retrieval does not establish passage-level support. No automatic promotion.']
    (OUT/'summary.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('\n'.join(lines),flush=True)


if __name__=='__main__':main()
