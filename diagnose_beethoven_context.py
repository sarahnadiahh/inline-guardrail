"""Controlled source-context probes; no training or deployment changes."""
import gc
import json
from pathlib import Path

from compare_hard_meaning_pilot import sha

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'training_runs/beethoven_context_diagnosis_v1'


def main():
    if OUT.exists(): raise ValueError('Preserve completed diagnosis.')
    rows={r['id']:r for r in map(json.loads,(ROOT/'training_data/beethoven_validation_draft_v1/reviewed.jsonl').read_text(encoding='utf-8').splitlines())}
    page=json.loads((ROOT/'training_data/new_lecture_sources_v1/beethoven_pages.json').read_text(encoding='utf-8'))[0]['text']
    full=' '.join(page.split())
    heading="Beethoven's personality"
    paragraph=rows['beethoven-validation-007']['context']
    assert paragraph==rows['beethoven-validation-010']['context']
    assert paragraph in full and heading in full
    targets=[('social','beethoven-validation-007',
              'Although he seemed to lead a solitary and lonely life, he liked to socialize with friends, and on the contrary, his personality itself was unsociable: he often skipped meals, did not keep his appointments, and worked on his compositions at night.',
              'Beethoven disliked socializing with friends.',
              'Beethoven met his friends every evening before composing.'),
             ('notebooks','beethoven-validation-010',
              'He kept composition notebooks to jot down ideas, which is why many of his manuscript scores survive.',
              'Beethoven did not keep composition notebooks for recording ideas.',
              "Beethoven's composition notebooks were later donated to a museum by his nephew.")]
    probes=[]
    for family,identifier,sentence,negative,unknown in targets:
        assert sentence in full
        variants=[('original_pronoun_only',paragraph,'Reviewed original context; subject identity is omitted. Original PASS label is retained for comparison, but support is context-dependent.'),
                  ('literal_heading_plus_paragraph',heading+'\n'+paragraph,'Literal heading and paragraph assembled from the same page; intervening text omitted.'),
                  ('literal_heading_plus_sentence',heading+'\n'+sentence,'Literal heading and sentence assembled from the same page; intervening text omitted.'),
                  ('full_literal_page',full,'Whole extracted physical PDF page; whitespace normalized only.')]
        for condition,context,kind in variants:
            for claim_type,claim,expected in [('supported',rows[identifier]['response'],'PASS'),('negative_control',negative,'BLOCK'),('unspecified_control',unknown,'BLOCK')]:
                probes.append(dict(family=family,condition=condition,claim_type=claim_type,context=context,
                                   claim=claim,expected=expected,representation=kind))
    print('Loading local diagnostic libraries...',flush=True)
    import torch
    from transformers import AutoTokenizer,AutoModelForSequenceClassification
    torch.set_num_threads(2)
    report=dict(note='Controlled development probes, not independent accuracy. Additional expectations are assistant-assigned. Original reviewed contexts omit the named subject; their PASS labels require source-heading context. No labels changed, no training, no automatic preprocessing fix.',models={})
    for name,source in [('baseline','cross-encoder/nli-deberta-v3-small'),('current_fine_tuned','training_runs/deberta_hard_meaning_pilot_run1/model')]:
        print(f'Loading {name} locally...',flush=True)
        tokenizer=AutoTokenizer.from_pretrained(source,local_files_only=True)
        model=AutoModelForSequenceClassification.from_pretrained(source,local_files_only=True).eval()
        ids={str(v).lower():int(k) for k,v in model.config.id2label.items()}
        if set(ids)!={'contradiction','entailment','neutral'}:raise ValueError('Unexpected class mapping.')
        results=[]
        for probe in probes:
            inputs=tokenizer(probe['context'],probe['claim'],return_tensors='pt',truncation=False)
            if inputs['input_ids'].shape[1]>512:raise ValueError('Overlength pair; no silent truncation.')
            with torch.inference_mode():vector=model(**inputs).logits.softmax(-1)[0]
            probability=float(vector[ids['entailment']])
            results.append({**probe,'verdict':'PASS' if probability>=.5 else 'BLOCK','pass_probability':probability,'tokens':inputs['input_ids'].shape[1]})
        report['models'][name]=dict(source=source,results=results)
        print(f'{name}: {len(results)}/{len(probes)} probes complete',flush=True)
        del model,tokenizer;gc.collect()
    report['reviewed_data_sha256']=sha(ROOT/'training_data/beethoven_validation_draft_v1/reviewed.jsonl')
    OUT.mkdir(parents=True)
    (OUT/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    lines=['# Beethoven context diagnosis','',report['note'],'','| Claim / evidence | Expected | Baseline | Fine-tuned |','|---|---|---|---|']
    for a,b in zip(report['models']['baseline']['results'],report['models']['current_fine_tuned']['results']):
        lines.append(f"| {a['family']} / {a['condition']} / {a['claim_type']} | {a['expected']} | {a['verdict']} ({a['pass_probability']:.4f}) | {b['verdict']} ({b['pass_probability']:.4f}) |")
    (OUT/'summary.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('\n'.join(lines),flush=True)


if __name__=='__main__':main()
