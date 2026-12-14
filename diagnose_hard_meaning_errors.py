"""Controlled representation probes; never optimize model weights or deploy."""
import csv
import gc
import json
import random
from collections import Counter
from pathlib import Path

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'training_runs/hard_meaning_error_diagnosis_v1'


def main():
    if OUT.exists():raise ValueError('Preserve completed diagnosis.')
    print('Loading local diagnostic libraries...',flush=True)
    import torch
    from transformers import AutoTokenizer,AutoModelForSequenceClassification
    from train_nli import configure_trainable_layers,resolve_focus_indices,focus_batch_indices,read_examples
    torch.set_num_threads(2)
    focus=read_examples(ROOT/'training_data/hard_meaning_mix_v1/focus_training.jsonl')
    training=read_examples(ROOT/'training_data/hard_meaning_mix_v1/train.jsonl')
    cases={r['id']:r for r in focus}
    causal=cases['hard-meaning-001'];heading=cases['hard-meaning-020']
    probes=[]
    def add(family,condition,context,claim,label,kind):
        probes.append({'family':family,'condition':condition,'context':context,'claim':claim,
            'expected':'PASS' if label=='entailment' else 'BLOCK','representation_kind':kind})
    add('causal','original_full',causal['context'],causal['response'],'entailment','reviewed training pair')
    first=causal['context'].split('. ')[0]+'.'
    add('causal','literal_first_sentence',first,causal['response'],'entailment','literal source subset')
    add('causal','literal_claim_full_context',causal['context'],first,'entailment','claim wording changed to literal source sentence')
    add('causal','reverse_control_full',causal['context'],cases['hard-meaning-002']['response'],'contradiction','reviewed negative control')
    add('causal','reverse_control_short',first,cases['hard-meaning-002']['response'],'contradiction','literal source subset; original reviewed claim')
    add('heading','original_full',heading['context'],heading['response'],'contradiction','reviewed training pair')
    branch=heading['context'].split('\nWith participants:')[0]
    add('heading','literal_without_branch',branch,heading['response'],'contradiction','literal source subset')
    prose='Assessment methods: expert walkthrough and standards inspection are listed as methods without participants. Task-based usability sessions are listed as methods with participants.'
    add('heading','explicit_prose',prose,heading['response'],'contradiction','manually rewritten diagnostic evidence; not a source quotation')
    positive='Assessment methods\nWithout participants:\n- Task-based usability session\nWith participants:\n- Expert walkthrough\n- Standards inspection'
    add('heading','reassigned_heading_positive_control',positive,heading['response'],'entailment','synthetic changed facts; expected verdict intentionally changes')
    add('heading','supported_control_full',heading['context'],cases['hard-meaning-019']['response'],'entailment','reviewed positive control')
    report={'note':'Diagnostic-only controlled examples. Probes beyond original reviewed pairs have assistant-assigned expectations; source subsets and manual rewrites are labelled explicitly. No optimization, automatic preprocessing or serving changes. Do not treat these probes as independent final accuracy.', 'models':{}}
    for name,source in [('pretrained','cross-encoder/nli-deberta-v3-small'),
                        ('new_fine_tuned','training_runs/deberta_hard_meaning_pilot_run1/model')]:
        print('Loading',name,flush=True)
        tokenizer=AutoTokenizer.from_pretrained(source,local_files_only=True)
        model=AutoModelForSequenceClassification.from_pretrained(source,local_files_only=True).eval()
        ids={str(v).lower():int(k) for k,v in model.config.id2label.items()}
        results=[]
        for probe in probes:
            encoded=tokenizer(probe['context'],probe['claim'],truncation=False,return_tensors='pt')
            if encoded['input_ids'].shape[1]>512:raise ValueError('Pair exceeds token limit')
            with torch.inference_mode():scores=model(**encoded).logits.softmax(-1)[0]
            support=float(scores[ids['entailment']]);verdict='PASS' if support>=.5 else 'BLOCK'
            results.append({**probe,'verdict':verdict,'pass_probability':support})
            print(name,probe['family'],probe['condition'],verdict,f'{support:.4f}',flush=True)
        report['models'][name]={'source':source,'results':results}
        if name=='new_fine_tuned':
            # Backward-only check: prove supervised targets have a gradient path.
            # No optimizer is constructed and no parameter updates are performed.
            config=configure_trainable_layers(model,2)
            gradients=[]
            for row in [causal,heading]:
                model.zero_grad(set_to_none=True)
                encoded=tokenizer(row['context'],row['response'],return_tensors='pt')
                encoded['labels']=torch.tensor([ids[row['nli_label']]])
                loss=model(**encoded).loss;loss.backward()
                nonzero=[n for n,p in model.named_parameters() if p.grad is not None and bool(p.grad.abs().max()>0)]
                gradients.append({'id':row['id'],'supervised_loss':float(loss.detach()),
                    'parameters_with_nonzero_gradient':nonzero})
            report['backward_only_gradient_check']={'trainable_configuration':config,'cases':gradients,
                'optimizer_steps':0}
        del model,tokenizer;gc.collect()
    run=json.loads((ROOT/'training_runs/deberta_hard_meaning_pilot_run1/report.json').read_text(encoding='utf-8'))
    order=resolve_focus_indices(training,focus)
    random.Random(run['arguments']['seed']+1+1037).shuffle(order)
    count=Counter(i for update in range(run['selected_step']//run['arguments']['focus_every'])
                  for i in focus_batch_indices(order,update,run['arguments']['batch_size']))
    teacher=json.loads((ROOT/'training_data/hard_meaning_mix_v1/pretrained_teacher_logits.json').read_text(encoding='utf-8'))
    positions=resolve_focus_indices(training,[causal,heading])
    report['selected_checkpoint_exposure']={'step':run['selected_step'],
        'extra_focused_batches':run['selected_step']//run['arguments']['focus_every'],
        'cases':[{'id':training[i]['id'],'extra_focused_presentations':count[i],
            'direct_teacher_preservation_enabled':teacher['labels'][max(range(3),key=lambda j:teacher['rows'][i]['logits'][j])]==training[i]['nli_label']}
            for i in positions],
        'note':'Extra focus exposure only; ordinary shuffled training may add presentations. The saved step-75 checkpoint does not contain later training updates.'}
    OUT.mkdir()
    (OUT/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    lines=['# Targeted semantic-error diagnosis','',report['note'],'',
        '| Probe | Expected | Pretrained | New fine-tuned |', '|---|---|---|---|']
    for a,b in zip(report['models']['pretrained']['results'],report['models']['new_fine_tuned']['results']):
        lines.append(f"| {a['family']} / {a['condition']} | {a['expected']} | {a['verdict']} ({a['pass_probability']:.4f}) | {b['verdict']} ({b['pass_probability']:.4f}) |")
    lines+=['','Saved checkpoint exposure: '+json.dumps(report['selected_checkpoint_exposure']),
        '', 'Nonzero gradients show that the targets can influence the trainable parameters; they do not establish that optimization will solve them without regressions.']
    (OUT/'summary.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('Saved:',OUT/'report.json',flush=True)


if __name__=='__main__':main()
