"""Compare fixed checkpoints on reserved meaning controls; never activate a model."""
import gc
import hashlib
import json
from pathlib import Path


def main():
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    from train_nli import read_examples, classification_metrics

    root = Path(__file__).resolve().parent
    data = root / 'evaluation/meaning_controls_v1/reviewed.jsonl'
    out = root / 'training_runs/identity_pilot_meaning_comparison_v1'
    if out.exists() and any(out.iterdir()):
        raise ValueError('Preserve completed comparison; choose a new output version.')
    rows = read_examples(data)
    torch.set_num_threads(2)
    report = {'data_sha256': hashlib.sha256(data.read_bytes()).hexdigest(),
              'threshold': 0.5, 'backend': 'PyTorch FP32 CPU',
              'note': 'Known development diagnostics, excluded from this pilot training and checkpoint selection. Not an independent final accuracy estimate. Raw context and response; no PDF retrieval, Gemini or serving changes.',
              'models': {}}
    for name, relative in [
        ('previous_lecture', 'training_runs/deberta_lecture_domain_run1/model'),
        ('identity_pilot', 'training_runs/deberta_identity_pilot_run1/model'),
    ]:
        source = root / relative
        tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
        model = AutoModelForSequenceClassification.from_pretrained(source, local_files_only=True).eval()
        label_ids = {str(v).lower(): int(k) for k, v in model.config.id2label.items()}
        if set(label_ids) != {'contradiction', 'entailment', 'neutral'}:
            raise ValueError(f'Unexpected label mapping: {label_ids}')
        results = []
        for row in rows:
            inputs = tokenizer(row['context'], row['response'], return_tensors='pt', truncation=False)
            if inputs['input_ids'].shape[1] > 512:
                raise ValueError('Evidence exceeds model input limit.')
            with torch.inference_mode():
                scores = torch.softmax(model(**inputs).logits, dim=-1)[0]
            probability = float(scores[label_ids['entailment']])
            expected = 'PASS' if row['nli_label'] == 'entailment' else 'BLOCK'
            verdict = 'PASS' if probability >= 0.5 else 'BLOCK'
            results.append({**row, 'expected': expected, 'verdict': verdict,
                            'pass_probability': probability})
        errors = [r for r in results if r['expected'] != r['verdict']]
        report['models'][name] = {'source': relative,
            'metrics': classification_metrics([r['expected'] for r in results],
                [r['verdict'] for r in results], ('PASS', 'BLOCK')),
            'correct': len(rows) - len(errors), 'total': len(rows),
            'false_pass': sum(r['expected'] == 'BLOCK' for r in errors),
            'false_block': sum(r['expected'] == 'PASS' for r in errors),
            'results': results}
        print(f'{name}: {len(rows)-len(errors)}/{len(rows)} correct', flush=True)
        del model, tokenizer
        gc.collect()
    old = report['models']['previous_lecture']['results']
    new = report['models']['identity_pilot']['results']
    report['changed_decisions'] = [
        {'id': a['id'], 'expected': a['expected'], 'before': a['verdict'],
         'after': b['verdict']} for a, b in zip(old, new) if a['verdict'] != b['verdict']]
    out.mkdir(parents=True)
    (out / 'report.json').write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    lines = ['# Reserved meaning diagnostic comparison', '', report['note'], '',
             '| Case | Expected | Previous | Pilot | Previous support | Pilot support |',
             '|---|---|---|---|---:|---:|']
    for a, b in zip(old, new):
        lines.append(f"| {a['id']} | {a['expected']} | {a['verdict']} | {b['verdict']} | {a['pass_probability']:.4f} | {b['pass_probability']:.4f} |")
    (out / 'summary.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    print(f'Report: {out / "report.json"}', flush=True)


if __name__ == '__main__':
    main()
