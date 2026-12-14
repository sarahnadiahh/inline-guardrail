"""Read-only data coverage and cached-error audit; no relabelling or inference."""
from collections import Counter,defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
from train_nli import LABELS,read_examples,read_teacher_logits,audit_splits

ROOT=Path(__file__).resolve().parent
DATA=ROOT/'training_data/context_contrast_mix_v1'
OUT=ROOT/'training_runs/training_coverage_audit_v1'


def source_family(row):
    if row.get('filename'):return 'Lecture PDF: '+row['filename']
    if row.get('source')=='WANLI':return 'General NLI: WANLI'
    if 'paws_label' in row or str(row.get('id','')).startswith('paws-'):return 'Reviewed PAWS pairs'
    if row.get('source')=='Synthetic active/passive training draft':return 'Synthetic role/voice templates'
    if row.get('contrast_id'):return 'Synthetic context contrasts'
    if str(row.get('id','')).startswith('hard-'):return 'Synthetic targeted meaning examples'
    if str(row.get('id','')).startswith('identity-validation-'):return 'Synthetic identity validation'
    return row.get('source') or 'Other reviewed synthetic controls'


def distribution(rows):
    groups=defaultdict(list)
    for row in rows:groups[source_family(row)].append(row)
    return {name:{'examples':len(items),'share':len(items)/len(rows),
        'labels':dict(Counter(r['nli_label'] for r in items)),
        'unique_contexts':len({r['context'] for r in items}),
        'median_context_words':statistics.median(len(r['context'].split()) for r in items)}
        for name,items in groups.items()}


def main():
    if OUT.exists():raise ValueError('Preserve the completed audit.')
    splits={name:read_examples(DATA/(name+'.jsonl')) for name in ['train','validation','paraphrase_validation','test']}
    audit=audit_splits(splits)
    teacher=read_teacher_logits(DATA/'pretrained_teacher_logits.json',DATA/'train.jsonl',splits['train'])
    teacher_counts=defaultdict(Counter)
    for row,logits in zip(splits['train'],teacher):
        exps=[math.exp(x-max(logits)) for x in logits]
        support=exps[LABELS.index('entailment')]/sum(exps)
        family=source_family(row);counts=teacher_counts[family]
        counts['examples']+=1
        counts['three_class_disagreements']+=LABELS[max(range(3),key=lambda i:logits[i])]!=row['nli_label']
        counts['binary_disagreements']+=(support>=.5)!=(row['nli_label']=='entailment')
    saved=json.loads((ROOT/'training_runs/hard_meaning_pretrained_comparison_v1/report.json').read_text(encoding='utf-8'))
    validation=splits['validation'];predicted=saved['models']['new_fine_tuned']['datasets']['development_validation_371']['predictions']
    if len(validation)!=len(predicted):raise ValueError('Validation count differs')
    by_source=defaultdict(Counter);by_label=defaultdict(Counter);errors=[]
    for row,prediction in zip(validation,predicted):
        if row['context']!=prediction['context'] or row['response']!=prediction['claim']:
            raise ValueError('Validation ordering differs from saved predictions')
        family=source_family(row);label=row['nli_label'];gold='PASS' if label=='entailment' else 'BLOCK'
        kind='correct' if prediction['verdict']==gold else ('false_PASS' if gold=='BLOCK' else 'false_BLOCK')
        for counter in [by_source[family],by_label[label]]:
            counter['examples']+=1;counter[kind]+=1
        if kind!='correct':errors.append({'id':prediction['id'],'source_family':family,'label':label,
            'error':kind,'context':row['context'],'claim':row['response'],
            'pass_probability':prediction['pass_probability'],
            'note':'Existing development error; model disagreement does not establish a bad ground-truth label.'})
    roles=[r for r in splits['train'] if r.get('source')=='Synthetic active/passive training draft']
    report={'note':'Read-only audit. Label balance and source proportions are measured; source coverage gaps do not prove causes of errors. Cached teacher disagreements are not automatic label corrections. Context-word counts are whitespace counts, not tokenizer counts. Existing validation is known development data.',
        'data_hashes':{name:hashlib.sha256((DATA/(name+'.jsonl')).read_bytes()).hexdigest() for name in splits},
        'split_audit':audit,'source_coverage':{name:distribution(rows) for name,rows in splits.items()},
        'cached_pretrained_training_disagreements':{k:dict(v) for k,v in teacher_counts.items()},
        'role_voice_structure':{'examples':len(roles),'distinct_template_keys':len({r.get('template_key') for r in roles}),
            'families':dict(Counter(r.get('role_family') for r in roles))},
        'saved_candidate_validation_errors_by_source':{k:dict(v) for k,v in by_source.items()},
        'saved_candidate_validation_errors_by_label':{k:dict(v) for k,v in by_label.items()},
        'validation_errors':errors}
    OUT.mkdir()
    (OUT/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    with (OUT/'development_error_inventory.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(errors[0]));writer.writeheader();writer.writerows(errors)
    lines=['# Training-data coverage audit','',report['note'],'',
        '## Training mixture','', '| Source | Pairs | Share | Median evidence words |', '|---|---:|---:|---:|']
    for name,info in report['source_coverage']['train'].items():
        lines.append(f"| {name} | {info['examples']} | {info['share']:.1%} | {info['median_context_words']} |")
    lines+=['','## Current development-validation errors','',
        '| Source | Cases | Correct | False PASS | False BLOCK |','|---|---:|---:|---:|---:|']
    for family,c in by_source.items():
        lines.append(f"| {family} | {c['examples']} | {c['correct']} | {c['false_PASS']} | {c['false_BLOCK']} |")
    lines+=['','## Training implications','',
        'The 36 lecture-derived training pairs cover one Haptics deck; there are no Mozart/history prose training sources in this mixture. This is a coverage gap, not a requirement to train on the evaluated Mozart/history decks.',
        'General WANLI examples dominate the validation-selection metric. A small task-specific gain can be outweighed by a few general NLI decisions.',
        'The 288 role/voice examples use 36 template keys and four role families. Template expansion increases row count without guaranteeing comparable linguistic diversity.',
        'Do not relabel examples because a model disagrees. Review the exact context, especially omitted subjects and unsupported specificity.',
        'Next useful data work: independently sourced lecture-style training passages with literal titles/subjects preserved, plus reviewed supported, contradicted and unspecified claims. Reserve separate documents before selection. Keep general NLI validation as a regression measure; report a separate task-specific development score.',
        'No data, thresholds, models or serving settings were changed.']
    (OUT/'summary.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('\n'.join(lines))
    print('Errors by NLI label:',dict(by_label))


if __name__=='__main__':main()
