"""Conservative three-class fine-tuning, with document-level leakage checks."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import random

LABELS = ('contradiction', 'entailment', 'neutral')


def configure_trainable_layers(model, last_layers=None):
    """Optionally freeze embeddings/lower encoder layers, retaining the NLI head."""
    if last_layers is not None:
        encoder = getattr(model.base_model, 'encoder', None)
        layers = getattr(encoder, 'layer', None)
        if layers is None or not 1 <= last_layers <= len(layers):
            raise ValueError('train-last-layers must be within the encoder layer count.')
        for parameter in model.base_model.parameters():
            parameter.requires_grad = False
        for layer in layers[-last_layers:]:
            for parameter in layer.parameters():
                parameter.requires_grad = True
    return {'last_encoder_layers':last_layers,
            'trainable_parameters':sum(p.numel() for p in model.parameters() if p.requires_grad),
            'total_parameters':sum(p.numel() for p in model.parameters())}


def set_training_mode(model, last_layers=None):
    model.train()
    if last_layers is not None:
        # Keep dropout disabled in the frozen representation-producing blocks.
        model.base_model.eval()
        for layer in model.base_model.encoder.layer[-last_layers:]:
            layer.train()


def read_teacher_logits(path, training_path, rows):
    data = json.loads(path.read_text(encoding='utf-8'))
    if data['training_sha256'] != hashlib.sha256(training_path.read_bytes()).hexdigest():
        raise ValueError('Teacher scores do not match the training file')
    if data['labels'] != list(LABELS) or len(data['rows']) != len(rows):
        raise ValueError('Teacher score labels/count do not match')
    result = []
    for row, cached in zip(rows, data['rows']):
        expected = [text_key(row['context']),text_key(row['response'])]
        logits = cached['logits']
        if cached['pair_hashes'] != expected or len(logits)!=3 or not all(math.isfinite(x) for x in logits):
            raise ValueError('Teacher score alignment or values invalid')
        result.append(logits)
    return result


def preservation_loss(student, teacher, mask, temperature=2.0):
    """Selective teacher KL on canonical NLI logits; teacher receives no gradients."""
    import torch.nn.functional as F
    if not mask.any():
        return student.sum()*0
    return F.kl_div(F.log_softmax(student[mask]/temperature,dim=-1),
                    F.softmax(teacher[mask].detach()/temperature,dim=-1),
                    reduction='batchmean') * temperature**2


def role_ranking_pairs(rows):
    """Pair opposite labels for identical synthetic role evidence, never across sources."""
    groups = {}
    for index, row in enumerate(rows):
        if not row.get('role_family'):
            continue
        key = (row['group'], text_key(row['context']))
        groups.setdefault(key, {}).setdefault(row['nli_label'], []).append(index)
    return [(positive, negative) for labels in groups.values()
            for positive in labels.get('entailment', [])
            for negative in labels.get('contradiction', [])]


def ranking_penalty(positive, negative, margin=.2):
    """Margin on entailment probabilities, in addition to ordinary NLI loss."""
    return (margin - positive + negative).clamp(min=0).mean()


def text_key(text):
    return hashlib.sha256(' '.join(text.casefold().split()).encode()).hexdigest()


def resolve_focus_indices(training_rows, focus_rows):
    """Extra practice is allowed only on exact, label-consistent training pairs."""
    lookup={(text_key(r['context']),text_key(r['response'])):(i,r)
            for i,r in enumerate(training_rows)}
    indices=[]
    for row in focus_rows:
        match=lookup.get((text_key(row['context']),text_key(row['response'])))
        if match is None:
            raise ValueError('Every focus example must already be in the training split.')
        index,original=match
        if row['nli_label']!=original['nli_label'] or row['group']!=original['group']:
            raise ValueError('Focus labels and groups must match their training rows.')
        if index in indices:
            raise ValueError('Duplicate focused training example.')
        indices.append(index)
    if not indices:
        raise ValueError('Focus set cannot be empty.')
    return indices


def focus_batch_indices(order, update, batch_size):
    if not order or batch_size<1:
        raise ValueError('Focus order and batch size must be nonempty/positive.')
    return [order[(update*batch_size+i)%len(order)] for i in range(batch_size)]


def resolve_context_contrasts(training_rows, contrast_rows):
    indices=resolve_focus_indices(training_rows,contrast_rows)
    groups={}
    for row,index in zip(contrast_rows,indices):
        groups.setdefault(row['group'],[]).append((row,index))
    result=[]
    for group,items in groups.items():
        if len(items)!=3 or {r['nli_label'] for r,_ in items}!=set(LABELS):
            raise ValueError('Each context contrast needs one row per NLI class.')
        if len({text_key(r['response']) for r,_ in items})!=1 or len({text_key(r['context']) for r,_ in items})!=3:
            raise ValueError('Context contrasts must share one claim across three distinct contexts.')
        by_label={r['nli_label']:i for r,i in items}
        result.append((by_label['entailment'],by_label['contradiction'],by_label['neutral']))
    return result


def context_contrast_penalty(entailment_scores, margin=.2):
    if entailment_scores.ndim!=1 or len(entailment_scores)!=3:
        raise ValueError('Expected entailment scores for supporting, contradicting and neutral contexts.')
    return (margin+entailment_scores[1:]-entailment_scores[0]).clamp(min=0).mean()


def read_examples(path):
    rows = []
    pairs = set()
    for number, line in enumerate(path.read_text(encoding='utf-8-sig').splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        label = row.get('nli_label', row.get('label'))
        if label not in LABELS:
            raise ValueError(f'{path.name}:{number}: use entailment, contradiction or neutral; binary labels cannot identify neutral.')
        if any(not isinstance(row.get(key), str) or not row[key].strip() for key in ('context', 'response', 'group')):
            raise ValueError(f'{path.name}:{number}: context, response and source-document group are required.')
        pair = (text_key(row['context']), text_key(row['response']))
        if pair in pairs:
            raise ValueError(f'{path.name}:{number}: duplicate context/response pair.')
        pairs.add(pair)
        rows.append({**row, 'nli_label': label})
    if not rows:
        raise ValueError(f'{path}: no examples.')
    return rows


def audit_splits(splits):
    report = {}
    names = list(splits)
    for name, rows in splits.items():
        counts = Counter(r['nli_label'] for r in rows)
        if set(counts) != set(LABELS):
            raise ValueError(f'{name}: include all three NLI classes.')
        report[name] = {'examples': len(rows), 'documents': len({r['group'] for r in rows}), 'labels': dict(counts)}
    for index, left in enumerate(names):
        for right in names[index + 1:]:
            if {r['group'] for r in splits[left]} & {r['group'] for r in splits[right]}:
                raise ValueError(f'Source-document overlap between {left} and {right}. Keep entire documents in one split.')
            if {text_key(r['context']) for r in splits[left]} & {text_key(r['context']) for r in splits[right]}:
                raise ValueError(f'Duplicate source context across {left} and {right}, even though group names differ.')
    return report


def classification_metrics(gold, predictions, classes):
    per_class = {}
    for label in classes:
        tp = sum(a == label and b == label for a, b in zip(gold, predictions))
        fp = sum(a != label and b == label for a, b in zip(gold, predictions))
        fn = sum(a == label and b != label for a, b in zip(gold, predictions))
        precision = tp / (tp + fp) if tp + fp else 0
        recall = tp / (tp + fn) if tp + fn else 0
        per_class[label] = {'precision': precision, 'recall': recall,
                            'f1': 2 * precision * recall / (precision + recall) if precision + recall else 0,
                            'support': sum(a == label for a in gold)}
    return {'accuracy': sum(a == b for a, b in zip(gold, predictions)) / len(gold),
            'macro_f1': sum(m['f1'] for m in per_class.values()) / len(classes), 'per_class': per_class}


def checkpoint_eligible(validation, best_score, minimum_block_recall):
    metrics = validation['guardrail']
    return (metrics['macro_f1'] > best_score + 1e-8
            and metrics['per_class']['BLOCK']['recall'] + 1e-8 >= minimum_block_recall)


def guard_regressions(baseline_scores, current_scores):
    """Reject losing a previously correct guard decision at the fixed .5 threshold."""
    if len(baseline_scores) != len(current_scores):
        raise ValueError('Guard example counts differ')
    regressions = []
    for old, new in zip(baseline_scores, current_scores):
        if (old['index'], old['gold']) != (new['index'], new['gold']):
            raise ValueError('Guard example alignment differs')
        old_label = 'PASS' if old['pass_probability'] >= .5 else 'BLOCK'
        new_label = 'PASS' if new['pass_probability'] >= .5 else 'BLOCK'
        if old_label == old['gold'] and new_label != new['gold']:
            regressions.append(old['index'])
    return regressions


def threshold_analysis(scores, minimum_block_recall, baseline_f1):
    """Validation-only analysis; does not change selection or serving thresholds."""
    if not scores:
        raise ValueError('Need all validation scores, not just errors.')
    gold = [row['gold'] for row in scores]
    table = []
    for threshold in [round(.5 + .05 * index, 2) for index in range(10)] + [.99]:
        predicted = ['PASS' if row['pass_probability'] >= threshold else 'BLOCK' for row in scores]
        result = classification_metrics(gold, predicted, ('PASS', 'BLOCK'))
        table.append({'threshold': threshold, **result,
                      'false_pass': sum(a == 'BLOCK' and b == 'PASS' for a,b in zip(gold,predicted)),
                      'false_block': sum(a == 'PASS' and b == 'BLOCK' for a,b in zip(gold,predicted)),
                      'eligible': result['macro_f1'] > baseline_f1 + 1e-8 and result['per_class']['BLOCK']['recall'] + 1e-8 >= minimum_block_recall})
    eligible = [row for row in table if row['eligible']]
    recommended = max(eligible, key=lambda row: (row['macro_f1'], row['threshold'])) if eligible else None
    return {'data_split': 'validation', 'grid': table, 'recommended': recommended,
            'note': 'Analysis only. Original checkpoint selection and API remain at threshold 0.5.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train', type=Path, required=True)
    parser.add_argument('--validation', type=Path, required=True)
    parser.add_argument('--test', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=Path('training_runs/nli_v2'))
    parser.add_argument('--source', default='cross-encoder/nli-distilroberta-base')
    parser.add_argument('--allow-download', action='store_true', help='Allow Hugging Face model download if not cached')
    parser.add_argument('--audit-only', action='store_true')
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--lr', type=float, default=5e-6)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--no-progress', action='store_true', help='Disable progress bars for redirected logs')
    parser.add_argument('--min-block-recall', type=float, help='Additional validation BLOCK recall floor; never lower than baseline')
    parser.add_argument('--skip-test', action='store_true', help='Do not score the test set while tuning on validation')
    parser.add_argument('--no-save-candidates', action='store_true', help='Disable per-epoch experimental checkpoint retention to save disk space')
    parser.add_argument('--reuse-candidate-checkpoint', action='store_true', help='Select the retained epoch folder directly instead of saving a duplicate model folder')
    parser.add_argument('--paraphrase-validation', type=Path, help='Separate held-out development set that guards against losing baseline-correct decisions')
    parser.add_argument('--eval-every-steps', type=int, default=0, help='Additional within-epoch validation interval; 0 keeps epoch-only evaluation')
    parser.add_argument('--teacher-scores', type=Path, help='Cached pretrained logits on training pairs only')
    parser.add_argument('--distillation-weight', type=float, default=0)
    parser.add_argument('--distillation-temperature', type=float, default=2)
    parser.add_argument('--ranking-weight', type=float, default=0, help='Auxiliary paired role-ranking loss weight; 0 preserves existing training')
    parser.add_argument('--pair-classification-weight', type=float, default=0, help='Extra three-class loss on paired role claims, anchoring their absolute scores')
    parser.add_argument('--ranking-every', type=int, default=8, help='Apply one role pair every N ordinary training batches')
    parser.add_argument('--train-last-layers', type=int, help='Train only the last N encoder layers and NLI head; freeze other backbone parameters')
    parser.add_argument('--focus-training', type=Path, help='Reviewed subset of --train receiving extra supervised practice')
    parser.add_argument('--focus-weight', type=float, default=0)
    parser.add_argument('--focus-every', type=int, default=4, help='Add one focused batch every N ordinary batches')
    parser.add_argument('--context-contrasts', type=Path, help='Training subset grouped as identical-claim, three-context triplets')
    parser.add_argument('--context-contrast-weight',type=float,default=0)
    parser.add_argument('--context-contrast-every',type=int,default=1)
    parser.add_argument('--context-contrast-margin',type=float,default=.2)
    parser.add_argument('--max-steps-per-epoch',type=int,default=0,help='0 uses all batches; positive values cap each epoch')
    args = parser.parse_args()
    if args.reuse_candidate_checkpoint and args.no_save_candidates:
        parser.error('reuse-candidate-checkpoint requires candidate retention')
    if args.eval_every_steps < 0:
        parser.error('eval-every-steps must be nonnegative')
    if not math.isfinite(args.distillation_weight) or args.distillation_weight < 0 or not math.isfinite(args.distillation_temperature) or args.distillation_temperature <= 0:
        parser.error('distillation weight must be nonnegative and temperature positive')
    if args.distillation_weight and not args.teacher_scores:
        parser.error('distillation requires cached teacher scores')
    if args.epochs < 1 or args.batch_size < 1 or args.lr <= 0:
        parser.error('epochs, batch-size and learning rate must be positive')
    if args.train_last_layers is not None and args.train_last_layers < 1:
        parser.error('train-last-layers must be positive')
    if args.ranking_weight < 0 or args.pair_classification_weight < 0 or args.ranking_every < 1:
        parser.error('ranking-weight must be nonnegative and ranking-every positive')
    if args.min_block_recall is not None and not 0 <= args.min_block_recall <= 1:
        parser.error('min-block-recall must be between 0 and 1')
    if not math.isfinite(args.focus_weight) or args.focus_weight<0 or args.focus_every<1:
        parser.error('focus-weight must be nonnegative and focus-every positive')
    if bool(args.focus_training) != bool(args.focus_weight):
        parser.error('Use focus-training and a positive focus-weight together')
    if not math.isfinite(args.context_contrast_weight) or args.context_contrast_weight<0 or args.context_contrast_every<1:
        parser.error('Context contrast weight must be nonnegative and interval positive')
    if bool(args.context_contrasts)!=bool(args.context_contrast_weight):
        parser.error('Use context-contrasts and a positive context-contrast-weight together')
    if not math.isfinite(args.context_contrast_margin) or not 0<=args.context_contrast_margin<=1 or args.max_steps_per_epoch<0:
        parser.error('Contrast margin must be in [0,1]; max-steps-per-epoch must be nonnegative')
    try:
        splits = {name: read_examples(path) for name, path in [('train', args.train), ('validation', args.validation), ('test', args.test)]}
        if args.paraphrase_validation:
            splits['paraphrase_validation'] = read_examples(args.paraphrase_validation)
        audit = audit_splits(splits)
        teacher_logits = read_teacher_logits(args.teacher_scores,args.train,splits['train']) if args.distillation_weight else None
        focus_rows=read_examples(args.focus_training) if args.focus_training else []
        focus_indices=resolve_focus_indices(splits['train'],focus_rows) if focus_rows else []
        contrast_rows=read_examples(args.context_contrasts) if args.context_contrasts else []
        context_contrasts=resolve_context_contrasts(splits['train'],contrast_rows) if contrast_rows else []
    except (ValueError, OSError) as error:
        parser.error(str(error))
    print(json.dumps(audit, indent=2), flush=True)
    if focus_indices:
        print(f'Focused training subset: {len(focus_indices)} pairs; weight={args.focus_weight}; interval={args.focus_every}',flush=True)
    if context_contrasts:
        print(f'Context contrasts: {len(context_contrasts)} complete triplets; weight={args.context_contrast_weight}',flush=True)
    ranking_pairs = role_ranking_pairs(splits['train'])
    if (args.ranking_weight or args.pair_classification_weight) and not ranking_pairs:
        parser.error('Ranking needs matched role-family entailment/contradiction training examples.')
    if args.audit_only:
        return
    if args.output.exists() and any(args.output.iterdir()):
        parser.error('Output folder is not empty. Choose a new run folder to preserve prior experiments.')
    print('Loading training dependencies...', flush=True)
    import torch
    from tqdm.auto import tqdm
    from torch.utils.data import DataLoader
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    random.seed(args.seed); torch.manual_seed(args.seed); torch.set_num_threads(2)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}. No production model will be overwritten.', flush=True)
    print('Loading tokenizer and pretrained NLI weights...', flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.source, local_files_only=not args.allow_download)
    # No num_labels override or ignore_mismatched_sizes: retain the original head.
    model = AutoModelForSequenceClassification.from_pretrained(args.source, local_files_only=not args.allow_download)
    label_ids = {label.lower(): int(index) for index, label in model.config.id2label.items()}
    if set(label_ids) != set(LABELS) or model.config.num_labels != 3:
        parser.error('Source must be a three-class NLI model with explicit semantic labels.')
    model.to(device)
    try:
        trainable_configuration = configure_trainable_layers(model,args.train_last_layers)
    except ValueError as error:
        parser.error(str(error))
    print('Trainable parameters: '+json.dumps(trainable_configuration),flush=True)

    def progress(iterable, description, unit):
        return tqdm(iterable, desc=description, unit=unit, mininterval=1.0,
                    dynamic_ncols=True, disable=args.no_progress,
                    bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed} elapsed, {remaining} remaining{postfix}]')

    def encode(rows, name):
        encoded = []
        for index, row in enumerate(progress(rows, f'Preparing {name}', 'example')):
            item = tokenizer(row['context'], row['response'], truncation=False)
            if len(item['input_ids']) > 512:
                raise ValueError(f'Example {index + 1} exceeds 512 tokens. Select the actual supporting passage before training.')
            item['labels'] = label_ids[row['nli_label']]
            if name=='train' and teacher_logits is not None:
                values = teacher_logits[index]
                item['_teacher_logits'] = values
                item['_teacher_mask'] = LABELS[max(range(3),key=lambda i:values[i])]==row['nli_label']
            encoded.append(item)
        return encoded

    print('Preparing input pairs (no evidence truncation)...', flush=True)
    encoded = {name: encode(rows, name) for name, rows in splits.items()}

    def collate(items):
        features = [{k: v for k, v in item.items() if k != 'labels' and not k.startswith('_teacher_')} for item in items]
        batch = tokenizer.pad(features, padding=True, return_tensors='pt')
        batch['labels'] = torch.tensor([item['labels'] for item in items], dtype=torch.long)
        if '_teacher_logits' in items[0]:
            batch['_teacher_logits'] = torch.tensor([item['_teacher_logits'] for item in items],dtype=torch.float32)
            batch['_teacher_mask'] = torch.tensor([item['_teacher_mask'] for item in items],dtype=torch.bool)
        return {key: value.to(device) for key, value in batch.items()}

    def evaluate(name, description):
        print(f'{description}: {len(splits[name])} examples', flush=True)
        model.eval(); nli_gold = []; nli_predictions = []; binary_gold = []; binary_predictions = []; errors = []
        loader = DataLoader(encoded[name], batch_size=args.batch_size, collate_fn=collate)
        offset = 0
        score_rows = []
        with torch.no_grad():
            for batch in progress(loader, description, 'batch'):
                logits = model(**batch).logits
                probabilities = logits.softmax(-1)
                for index, scores in enumerate(probabilities):
                    row = splits[name][offset + index]
                    nli_gold.append(row['nli_label'])
                    nli_predictions.append(model.config.id2label[int(scores.argmax())].lower())
                    gold = 'PASS' if row['nli_label'] == 'entailment' else 'BLOCK'
                    predicted = 'PASS' if float(scores[label_ids['entailment']]) >= .5 else 'BLOCK'
                    binary_gold.append(gold); binary_predictions.append(predicted)
                    score_rows.append({'index': offset + index, 'gold': gold,
                                       'pass_probability': float(scores[label_ids['entailment']])})
                    if gold != predicted:
                        errors.append({**row, 'predicted': predicted, 'pass_probability': float(scores[label_ids['entailment']])})
                offset += len(probabilities)
        return {'nli': classification_metrics(nli_gold, nli_predictions, LABELS),
                'guardrail': classification_metrics(binary_gold, binary_predictions, ('PASS', 'BLOCK')), 'errors': errors,
                'scores': score_rows}

    args.output.mkdir(parents=True, exist_ok=True)
    report = {'arguments': {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
              'data_audit': audit, 'label_ids': label_ids, 'trainable_configuration':trainable_configuration,
              'validation_baseline': evaluate('validation', 'Baseline validation'), 'epochs': []}
    if focus_indices:
        report['focus_configuration']={'training_subset_examples':len(focus_indices),
            'sha256':hashlib.sha256(args.focus_training.read_bytes()).hexdigest(),
            'weight':args.focus_weight,'every_ordinary_batches':args.focus_every,
            'policy':'Extra three-class supervision on exact existing training rows only; no evaluation examples or extra teacher targets.'}
    if context_contrasts:
        report['context_contrast_configuration']={'groups':len(context_contrasts),
            'sha256':hashlib.sha256(args.context_contrasts.read_bytes()).hexdigest(),
            'weight':args.context_contrast_weight,'margin':args.context_contrast_margin,
            'every_ordinary_batches':args.context_contrast_every,
            'policy':'Three-class CE plus entailment-score margin on same-claim triplets drawn only from the training split.'}
    if teacher_logits is not None:
        report['preservation'] = {'teacher_scores_sha256':hashlib.sha256(args.teacher_scores.read_bytes()).hexdigest(),
            'eligible_training_rows':sum(item['_teacher_mask'] for item in encoded['train']),
            'policy':'Add teacher KL only where pretrained three-class argmax agrees with human training label. Validation/test/guard examples are never distilled.'}
        print(f'Preservation active: {report["preservation"]["eligible_training_rows"]}/{len(encoded["train"])} training rows; '
              f'weight={args.distillation_weight}; temperature={args.distillation_temperature}',flush=True)
    if args.paraphrase_validation:
        report['paraphrase_baseline'] = evaluate('paraphrase_validation', 'Baseline paraphrase validation')
    report['periodic_checks'] = []
    def check_guard(description):
        if not args.paraphrase_validation:
            return None, []
        current = evaluate('paraphrase_validation', description)
        return current, guard_regressions(report['paraphrase_baseline']['scores'], current['scores'])
    best_score = report['validation_baseline']['guardrail']['macro_f1']
    minimum_block_recall = max(report['validation_baseline']['guardrail']['per_class']['BLOCK']['recall'],
                               args.min_block_recall or 0)
    report['selection_rule'] = {'metric': 'validation guardrail macro-F1', 'minimum_block_recall': minimum_block_recall,
                                'floor_reference': 'source validation BLOCK recall or higher requested floor',
                                'paraphrase_guard': 'No baseline-correct guard decisions may regress at threshold 0.5' if args.paraphrase_validation else None}
    print(f'Checkpoint requirement: improved validation macro-F1 AND BLOCK recall >= {minimum_block_recall:.3f}', flush=True)
    best_epoch = 0
    best_checkpoint = None
    best_step = None
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=.01)
    generator = torch.Generator().manual_seed(args.seed)
    loader = DataLoader(encoded['train'], batch_size=args.batch_size, shuffle=True, generator=generator, collate_fn=collate)
    steps_per_epoch=min(len(loader),args.max_steps_per_epoch or len(loader))
    print(f'Role-ranking pairs: {len(ranking_pairs)}; weight={args.ranking_weight}; interval={args.ranking_every}', flush=True)
    for epoch in range(1, args.epochs + 1):
        set_training_mode(model,args.train_last_layers); loss_sum = 0
        ranking_order = list(ranking_pairs)
        random.Random(args.seed + epoch).shuffle(ranking_order)
        ranking_updates = 0
        ranking_loss_sum = 0
        preservation_sum = 0
        focus_order=list(focus_indices)
        random.Random(args.seed+epoch+1037).shuffle(focus_order)
        focus_updates=0;focus_loss_sum=0
        contrast_order=list(context_contrasts)
        random.Random(args.seed+epoch+2037).shuffle(contrast_order)
        contrast_updates=0;contrast_loss_sum=0
        print(f'Training epoch {epoch}/{args.epochs}: {steps_per_epoch} batches on {device}', flush=True)
        training = progress(range(1,steps_per_epoch+1), f'Training epoch {epoch}/{args.epochs}', 'batch')
        iterator=iter(loader)
        for step in training:
            batch=next(iterator)
            optimizer.zero_grad(set_to_none=True)
            teacher = batch.pop('_teacher_logits',None)
            teacher_mask = batch.pop('_teacher_mask',None)
            output = model(**batch)
            loss = output.loss
            if teacher is not None:
                canonical = output.logits[:,[label_ids[label] for label in LABELS]]
                preserve = preservation_loss(canonical,teacher,teacher_mask,args.distillation_temperature)
                loss = loss + args.distillation_weight*preserve
                preservation_sum += float(preserve.detach())
            if (args.ranking_weight or args.pair_classification_weight) and step % args.ranking_every == 0:
                positive, negative = ranking_order[ranking_updates % len(ranking_order)]
                paired = collate([encoded['train'][positive], encoded['train'][negative]])
                paired.pop('_teacher_logits',None); paired.pop('_teacher_mask',None)
                # eval disables dropout for a cleaner paired comparison; gradients
                # remain enabled. Restore train mode for the ordinary NLI batches.
                model.eval()
                pair_output = model(**paired)
                pair_scores = pair_output.logits.softmax(-1)[:, label_ids['entailment']]
                pair_loss = ranking_penalty(pair_scores[:1], pair_scores[1:])
                set_training_mode(model,args.train_last_layers)
                loss = loss + args.ranking_weight * pair_loss + args.pair_classification_weight * pair_output.loss
                ranking_updates += 1
                ranking_loss_sum += float(pair_loss.detach())
            if focus_order and step % args.focus_every == 0:
                selected=focus_batch_indices(focus_order,focus_updates,args.batch_size)
                focused=collate([encoded['train'][index] for index in selected])
                focused.pop('_teacher_logits',None);focused.pop('_teacher_mask',None)
                focus_loss=model(**focused).loss
                loss=loss+args.focus_weight*focus_loss
                focus_updates+=1;focus_loss_sum+=float(focus_loss.detach())
            if contrast_order and step % args.context_contrast_every == 0:
                indices=contrast_order[contrast_updates%len(contrast_order)]
                triplet=collate([encoded['train'][index] for index in indices])
                triplet.pop('_teacher_logits',None);triplet.pop('_teacher_mask',None)
                triplet_output=model(**triplet)
                support=triplet_output.logits.softmax(-1)[:,label_ids['entailment']]
                contrast_loss=triplet_output.loss+context_contrast_penalty(support,args.context_contrast_margin)
                loss=loss+args.context_contrast_weight*contrast_loss
                contrast_updates+=1;contrast_loss_sum+=float(contrast_loss.detach())
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); optimizer.step()
            loss_sum += float(loss.detach())
            postfix = {'loss':f'{loss_sum / step:.4f}'}
            if teacher_logits is not None:
                postfix['preserve'] = f'{preservation_sum/step:.4f}'
            if focus_updates:
                postfix['focus']=f'{focus_loss_sum/focus_updates:.4f}'
            if contrast_updates:
                postfix['contrast']=f'{contrast_loss_sum/contrast_updates:.4f}'
            training.set_postfix(postfix, refresh=False)
            if args.eval_every_steps and step % args.eval_every_steps == 0 and step < steps_per_epoch:
                current = evaluate('validation', f'Validation epoch {epoch} step {step}')
                guard, regressions = check_guard(f'Paraphrase validation epoch {epoch} step {step}')
                eligible = checkpoint_eligible(current, best_score, minimum_block_recall) and not regressions
                print(f'Step {step}: F1={current["guardrail"]["macro_f1"]:.4f}; '
                      f'paraphrase regressions={len(regressions)}; eligible={eligible}', flush=True)
                report['periodic_checks'].append({'epoch':epoch, 'step':step, 'validation':current,
                    'paraphrase_validation':guard, 'guard_regressions':regressions, 'checkpoint_eligible':eligible})
                if eligible:
                    best_score = current['guardrail']['macro_f1']
                    best_epoch = epoch; best_step = step
                    best_checkpoint = args.output / 'model'
                    model.save_pretrained(best_checkpoint); tokenizer.save_pretrained(best_checkpoint)
                    print(f'Saved qualifying checkpoint at step {step}: {best_checkpoint}', flush=True)
                report['selected_epoch'] = best_epoch; report['selected_step'] = best_step
                report['selected_model'] = str(best_checkpoint) if best_checkpoint else 'source baseline; no eligible validation improvement'
                (args.output / 'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
                set_training_mode(model,args.train_last_layers)
        validation = evaluate('validation', f'Validation after epoch {epoch}')
        guard, regressions = check_guard(f'Paraphrase validation after epoch {epoch}')
        score = validation['guardrail']['macro_f1']
        calibration = threshold_analysis(validation['scores'], minimum_block_recall,
                                         report['validation_baseline']['guardrail']['macro_f1'])
        if args.paraphrase_validation:
            calibration['note'] += ' Alternative thresholds have not passed the paraphrase guard; do not activate them from this analysis alone.'
        candidate_path = None
        if not args.no_save_candidates:
            candidate_path = args.output / f'candidate_epoch_{epoch}'
            print(f'Retaining experimental epoch {epoch} at {candidate_path} (not activated)...', flush=True)
            model.save_pretrained(candidate_path); tokenizer.save_pretrained(candidate_path)
        eligible = checkpoint_eligible(validation, best_score, minimum_block_recall) and not regressions
        report['epochs'].append({'epoch': epoch, 'train_loss': loss_sum / steps_per_epoch, 'validation': validation,
                                 'training_batches':steps_per_epoch,'context_contrast_updates':contrast_updates,
                                 'mean_context_contrast_loss':contrast_loss_sum/contrast_updates if contrast_updates else None,
                                 'focus_updates':focus_updates,
                                 'mean_focus_loss':focus_loss_sum/focus_updates if focus_updates else None,
                                 'ranking_updates': ranking_updates,
                                 'mean_preservation_loss': preservation_sum/steps_per_epoch if teacher_logits is not None else None,
                                 'paraphrase_validation': guard, 'guard_regressions': regressions,
                                 'mean_ranking_loss': ranking_loss_sum / ranking_updates if ranking_updates else None,
                                 'checkpoint_eligible': eligible, 'candidate_checkpoint': str(candidate_path) if candidate_path else None,
                                 'threshold_analysis': calibration})
        print(f'Epoch {epoch}: validation guardrail macro-F1={score:.4f}; baseline/best={best_score:.4f}', flush=True)
        print(f'Validation BLOCK recall: {validation["guardrail"]["per_class"]["BLOCK"]["recall"]:.3f}; required >= {minimum_block_recall:.3f}', flush=True)
        if args.paraphrase_validation:
            print(f'Previously correct paraphrase-guard decisions lost: {len(regressions)}; required 0',flush=True)
        if calibration['recommended']:
            recommended = calibration['recommended']
            print(f'Validation-only threshold candidate: {recommended["threshold"]:.2f}; macro-F1={recommended["macro_f1"]:.4f}; BLOCK recall={recommended["per_class"]["BLOCK"]["recall"]:.3f}. Not applied automatically.', flush=True)
        else:
            print('No threshold in the validation grid improved baseline F1 while meeting the BLOCK-recall floor.', flush=True)
        if eligible:
            best_score = score; best_epoch = epoch; best_step = steps_per_epoch
            if args.reuse_candidate_checkpoint:
                best_checkpoint = candidate_path
                print(f'Selecting retained checkpoint: {best_checkpoint} (no duplicate copy)', flush=True)
            else:
                best_checkpoint = args.output / 'model'
                print(f'Saving improved checkpoint from epoch {epoch}...', flush=True)
                model.save_pretrained(best_checkpoint); tokenizer.save_pretrained(best_checkpoint)
        else:
            print('F1 improvement, BLOCK recall, or paraphrase guard requirement not met; checkpoint not promoted.', flush=True)
        (args.output / 'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    report['selected_epoch'] = best_epoch
    report['selected_step'] = best_step
    report['selected_model'] = 'source baseline; no eligible validation improvement' if best_epoch == 0 else str(best_checkpoint)
    if args.skip_test:
        report['test_evaluation'] = 'Skipped: this run is for validation-based development.'
        (args.output / 'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
        print(f'Test evaluation skipped. Report: {args.output / "report.json"}. Selected: {report["selected_model"]}', flush=True)
        return
    # Test data is used only after model selection, never to select epochs.
    del optimizer
    del model
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    print('Training complete. Loading baseline for final test evaluation...', flush=True)
    model = AutoModelForSequenceClassification.from_pretrained(args.source, local_files_only=not args.allow_download).to(device)
    report['test_baseline'] = evaluate('test', 'Final test - pretrained baseline')
    if best_epoch:
        del model
        if device.type == 'cuda': torch.cuda.empty_cache()
        print(f'Loading selected checkpoint from epoch {best_epoch}...', flush=True)
        model = AutoModelForSequenceClassification.from_pretrained(best_checkpoint, local_files_only=True).to(device)
        report['test_selected'] = evaluate('test', 'Final test - selected checkpoint')
    print('Writing final metrics and error report...', flush=True)
    (args.output / 'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(f'Report: {args.output / "report.json"}. Selected: {report["selected_model"]}', flush=True)


if __name__ == '__main__':
    main()
