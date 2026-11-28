"""Cache teacher predictions on training data only, plus expanded development guards."""
import hashlib
import json
from pathlib import Path

import torch
from tqdm.auto import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from train_nli import LABELS, audit_splits, read_examples, text_key

ROOT = Path(__file__).resolve().parent
DATA = ROOT/'training_data/deberta_paraphrase_mix_v2'
SOURCE = 'cross-encoder/nli-deberta-v3-small'


def main():
    path = DATA/'pretrained_teacher_logits.json'
    if path.exists():
        raise RuntimeError('Teacher cache exists; preserve the prior cache')
    rows = read_examples(DATA/'train.jsonl')
    guard = read_examples(DATA/'paraphrase_validation.jsonl')
    known = read_examples(ROOT/'training_data/paraphrase_diagnostic/cases.jsonl')
    expanded = guard + known
    audit_splits({'train':rows,'validation':read_examples(DATA/'validation.jsonl'),
                  'test':read_examples(DATA/'test.jsonl'),'paraphrase_validation':expanded})
    # Some added diagnostics are assistant-authored. Preserve their provenance;
    # these are known development checks, never new independent test evidence.
    guard_path = DATA/'expanded_paraphrase_validation.jsonl'
    if guard_path.exists():
        raise RuntimeError('Expanded guard already exists; preserve it')
    guard_path.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in expanded),encoding='utf-8')
    read_examples(guard_path)
    torch.set_num_threads(2)
    tokenizer = AutoTokenizer.from_pretrained(SOURCE,local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(SOURCE,local_files_only=True).eval()
    label_ids = {str(v).lower():int(k) for k,v in model.config.id2label.items()}
    assert set(label_ids)==set(LABELS)
    cached = []
    with torch.inference_mode():
        for start in tqdm(range(0,len(rows),4),desc='Caching pretrained training predictions',unit='batch',mininterval=1):
            group = rows[start:start+4]
            inputs = tokenizer([r['context'] for r in group],[r['response'] for r in group],
                               padding=True,truncation=False,return_tensors='pt')
            assert inputs['input_ids'].shape[1]<=512
            logits = model(**inputs).logits[:,[label_ids[label] for label in LABELS]].tolist()
            for row, values in zip(group,logits):
                cached.append({'pair_hashes':[text_key(row['context']),text_key(row['response'])],'logits':values})
    metadata = {'teacher_source':SOURCE,'labels':list(LABELS),
                'training_sha256':hashlib.sha256((DATA/'train.jsonl').read_bytes()).hexdigest(),
                'rows':cached,'policy':'Training pairs only. No validation/test/guard logits used for training.',
                'expanded_guard_note':'24 human-reviewed cases plus 12 previously inspected assistant-authored diagnostic variants; development only, not an independent test.'}
    path.write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    print(f'Cached {len(cached)} training predictions; expanded guard has {len(expanded)} cases. No training or deployment.',flush=True)


if __name__=='__main__':
    main()
