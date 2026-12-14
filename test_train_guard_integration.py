"""Exercise periodic selection with real small-model gradients and saved weights."""
import contextlib
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


class PeriodicSelectionTests(unittest.TestCase):
    def test_mid_epoch_selection_is_retained_when_later_checks_reject(self):
        import torch
        from transformers import AutoTokenizer, AutoModelForSequenceClassification, RobertaConfig, RobertaForSequenceClassification
        import train_nli
        root = Path(__file__).resolve().parent
        tokenizer = AutoTokenizer.from_pretrained('cross-encoder/nli-distilroberta-base',local_files_only=True)
        torch.manual_seed(42)
        model = RobertaForSequenceClassification(RobertaConfig(
            vocab_size=tokenizer.vocab_size,hidden_size=16,num_hidden_layers=1,
            num_attention_heads=2,intermediate_size=32,num_labels=3,
            id2label={0:'contradiction',1:'entailment',2:'neutral'},
            label2id={'contradiction':0,'entailment':1,'neutral':2}))
        workspace = root/'training_runs'
        workspace.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='guard_smoke_',dir=workspace) as folder:
            temp = Path(folder).resolve()
            self.assertTrue(temp.is_relative_to(root.resolve()))
            paths = {}
            for split, count in [('train',12),('validation',3),('test',3),('guard',3)]:
                rows = [{'group':f'{split}-{i}','context':f'The {split} document {i} says the shop opens at noon.',
                         'response':f'Claim {i}', 'nli_label':train_nli.LABELS[i%3]} for i in range(count)]
                paths[split] = temp/f'{split}.jsonl'
                paths[split].write_text(''.join(json.dumps(r)+'\n' for r in rows),encoding='utf-8')
            teacher_rows = []
            for row in train_nli.read_examples(paths['train']):
                values = [-1.,-1.,-1.]
                values[train_nli.LABELS.index(row['nli_label'])] = 2.
                teacher_rows.append({'pair_hashes':[train_nli.text_key(row['context']),train_nli.text_key(row['response'])],
                                     'logits':values})
            teacher_path = temp/'teacher.json'
            teacher_path.write_text(json.dumps({'training_sha256':hashlib.sha256(paths['train'].read_bytes()).hexdigest(),
                                               'labels':list(train_nli.LABELS),'rows':teacher_rows}),encoding='utf-8')
            output = temp/'run'
            arguments = ['train_nli.py','--source','tiny-smoke','--train',str(paths['train']),
                         '--validation',str(paths['validation']),'--test',str(paths['test']),
                         '--paraphrase-validation',str(paths['guard']),'--output',str(output),
                         '--batch-size','2','--epochs','1','--lr','0.00000001',
                         '--eval-every-steps','2','--skip-test','--no-save-candidates','--no-progress']
            arguments += ['--teacher-scores',str(teacher_path),'--distillation-weight','1']
            # Only the general-metric eligibility decisions are controlled here.
            # Actual guard inference, loss/backward, checkpoint writes and reload
            # are real. Pure tests separately verify metric/guard predicates.
            with patch('sys.argv',arguments), \
                 patch.object(AutoTokenizer,'from_pretrained',return_value=tokenizer), \
                 patch.object(AutoModelForSequenceClassification,'from_pretrained',return_value=model), \
                 patch.object(train_nli,'checkpoint_eligible',side_effect=[True,False,False]), \
                 contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                train_nli.main()
            report = json.loads((output/'report.json').read_text())
            self.assertEqual(len(report['periodic_checks']),2)
            self.assertEqual(report['preservation']['eligible_training_rows'],12)
            self.assertGreaterEqual(report['epochs'][0]['mean_preservation_loss'],0)
            self.assertEqual(report['selected_step'],2)
            self.assertEqual(report['selected_epoch'],1)
            self.assertFalse(report['epochs'][0]['checkpoint_eligible'])
            self.assertEqual(report['selected_model'],str(output/'model'))
            self.assertTrue((output/'model/model.safetensors').exists())
            self.assertFalse(list(output.glob('candidate_epoch_*')))
            saved = RobertaForSequenceClassification.from_pretrained(output/'model',local_files_only=True)
            self.assertEqual(saved.config.num_labels,3)
            self.assertIn('Skipped',report['test_evaluation'])


if __name__=='__main__':
    unittest.main()
