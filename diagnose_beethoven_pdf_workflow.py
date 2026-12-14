"""Full local retrieval comparison with explicitly annotated literal headings."""
import json
import argparse
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pdf_evidence
from compare_hard_meaning_pilot import sha

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'training_runs/beethoven_heading_workflow_v1'
# Deliberate document-specific annotations, not a general heading detector.
HEADINGS={1:["Expanded Orchestra", "Beethoven's personality"],
          2:["Journalism in Beethoven's time", 'His Nephew Karl'],
          3:['Brief Summery of Classical Era', 'Quiz']}


def headed_candidates(pages, candidates=None):
    candidates=pdf_evidence.chunks_for_pages(pages) if candidates is None else candidates
    texts={p['page']:p['text'] for p in pages}
    result=[]
    for candidate in candidates:
        text=texts[candidate['page']]
        start=text.find(candidate['excerpt'])
        if start<0:raise ValueError('Candidate must be a literal source span.')
        preceding=[(text.index(h),h) for h in HEADINGS.get(candidate['page'],[]) if h in text and text.index(h)<=start]
        row=dict(candidate)
        if preceding:
            position,heading=max(preceding)
            # Do not attach a heading to a passage crossing into another section.
            end=start+len(candidate['excerpt'])
            crosses=any(start<text.index(h)<end for h in HEADINGS[candidate['page']] if h in text)
            if not crosses and heading not in candidate['excerpt'] and heading!='Quiz':
                row['literal_heading']=heading
                row['body_excerpt']=candidate['excerpt']
                row['excerpt']=heading+'\n'+candidate['excerpt']
                row['heading_source_page']=candidate['page']
                row['heading_source_offset']=position
        result.append(row)
    return result


def main():
    global OUT
    parser=argparse.ArgumentParser()
    parser.add_argument('--sentence-passages',action='store_true')
    args=parser.parse_args()
    if args.sentence_passages:
        OUT=ROOT/'training_runs/beethoven_boundary_workflow_v1'
    if OUT.exists():raise ValueError('Preserve completed workflow diagnosis.')
    rows=[json.loads(s) for s in (ROOT/'training_data/beethoven_validation_context_v2/reviewed.jsonl').read_text(encoding='utf-8').splitlines()]
    pages=json.loads((ROOT/'training_data/new_lecture_sources_v1/beethoven_pages.json').read_text(encoding='utf-8'))
    if any(r['human_reviewed'] is not True for r in rows):raise ValueError('Review incomplete.')
    print('Loading current fine-tuned model locally; no Gemini requests...',flush=True)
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
            raise HTTPException(400,'Overlength pair.')
    class Prediction(dict):
        def model_dump(self):return dict(self)
    def verify(pair):
        key=(pair.context,pair.response)
        if key not in cache:
            validate(*key)
            inputs=tokenizer(*key,return_tensors='pt',truncation=False)
            with torch.inference_mode():vector=model(**inputs).logits.softmax(-1)[0]
            probability=float(vector[ids['entailment']])
            cache[key]=dict(verdict='PASS' if probability>=.5 else 'BLOCK',pass_probability=probability,block_probability=1-probability)
        return Prediction(cache[key])
    # Capture original before patching, so the prototype cannot recurse.
    original=pdf_evidence.chunks_for_pages
    annotated=headed_candidates(pages)
    report=dict(source=str(source.relative_to(ROOT)),weights_sha256=sha(source/'model.safetensors'),
        note='Known Beethoven development cases. Entire extracted PDF, existing retrieval top-3, claim processing and early-exit verification are used. The prototype uses manually annotated literal section headings and changes candidate text/ranking; it does not test a general automatic heading detector. No Gemini, training, production changes, or reserved test access.',arms={})
    arms=[('original',original),('literal_heading_prototype',lambda unused:annotated)]
    if args.sentence_passages:
        from experimental_pdf_passages import boundary_candidates
        boundary=boundary_candidates(pages)
        boundary_headed=headed_candidates(pages,boundary)
        arms=[('original',original),('sentence_boundaries',lambda unused:boundary),
              ('sentence_boundaries_with_headings',lambda unused:boundary_headed)]
        report['note']+=' Boundary arms replace candidate construction with literal complete sentence/paragraph spans and adjacent complete-unit windows up to 140 words. This is not a PDF layout parser. The heading arm still uses document-specific manual annotations. Overlength handling and retrieval remain the existing workflow.'
    for arm,provider in arms:
        results=[]
        with patch.object(pdf_evidence,'chunks_for_pages',provider):
            for i,row in enumerate(rows):
                workflow=pdf_evidence.check_pdf_answer(b'',row['response'],'',verify,SimpleNamespace,validate,pages=pages,structured_claims=[row['response']])
                expected='PASS' if row['nli_label']=='entailment' else 'BLOCK'
                results.append(dict(id=row['id'],expected=expected,actual=workflow['verdict'],checks=workflow['checks']))
                if (i+1)%6==0:print(f'{arm}: {i+1}/{len(rows)}',flush=True)
        report['arms'][arm]=dict(correct=sum(r['actual']==r['expected'] for r in results),total=len(results),
            false_pass=sum(r['actual']=='PASS' and r['expected']=='BLOCK' for r in results),
            false_block=sum(r['actual']=='BLOCK' and r['expected']=='PASS' for r in results),results=results)
    a=report['arms']['original']['results']
    report['paired_changes']={}
    for arm,result in report['arms'].items():
        if arm=='original':continue
        b=result['results']
        report['paired_changes'][arm]=dict(gains=[y['id'] for x,y in zip(a,b) if x['actual']!=x['expected'] and y['actual']==y['expected']],
            regressions=[y['id'] for x,y in zip(a,b) if x['actual']==x['expected'] and y['actual']!=y['expected']])
    report['unique_inference_pairs']=len(cache)
    OUT.mkdir(parents=True)
    (OUT/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    lines=['# Beethoven complete local retrieval diagnostic','',report['note'],'','| Arm | Correct | False PASS | False BLOCK |','|---|---:|---:|---:|']
    for arm,r in report['arms'].items():lines.append(f"| {arm} | {r['correct']}/{r['total']} | {r['false_pass']} | {r['false_block']} |")
    lines+=['','Paired changes: '+json.dumps(report['paired_changes'])]
    (OUT/'summary.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('\n'.join(lines),flush=True)


if __name__=='__main__':main()
