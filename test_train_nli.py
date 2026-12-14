import json
from pathlib import Path
import tempfile
import unittest
from train_nli import read_examples, audit_splits, classification_metrics, checkpoint_eligible, threshold_analysis


def rows(group, context):
    return [{'group': group, 'context': context, 'response': f'Claim {index}', 'nli_label': label}
            for index, label in enumerate(('entailment', 'contradiction', 'neutral'))]


class TrainingDataTests(unittest.TestCase):
    def test_preservation_loss_detaches_teacher_and_respects_mask(self):
        import torch
        from train_nli import preservation_loss
        student=torch.tensor([[0.,1.,0.],[2.,0.,0.]],requires_grad=True)
        teacher=torch.tensor([[0.,3.,0.],[0.,3.,0.]],requires_grad=True)
        loss=preservation_loss(student,teacher,torch.tensor([True,False]))
        loss.backward()
        self.assertGreater(loss.item(),0)
        self.assertIsNone(teacher.grad)
        self.assertTrue(torch.equal(student.grad[1],torch.zeros(3)))
        self.assertLess(student.grad[0,1].item(),0)
        self.assertAlmostEqual(preservation_loss(teacher,teacher,torch.tensor([True,True])).item(),0,places=6)

    def test_preservation_loss_handles_no_eligible_teacher_rows(self):
        import torch
        from train_nli import preservation_loss
        student=torch.randn(2,3,requires_grad=True)
        loss=preservation_loss(student,torch.randn(2,3),torch.tensor([False,False]))
        loss.backward()
        self.assertEqual(loss.item(),0)
        self.assertTrue(torch.equal(student.grad,torch.zeros_like(student)))

    def test_teacher_cache_rejects_wrong_data_or_alignment(self):
        import hashlib
        from train_nli import read_teacher_logits, text_key, LABELS
        with tempfile.TemporaryDirectory() as folder:
            data=Path(folder)/'train.jsonl';data.write_text('source bytes',encoding='utf-8')
            path=Path(folder)/'teacher.json'
            rows=[{'context':'Source','response':'Claim'}]
            payload={'training_sha256':hashlib.sha256(data.read_bytes()).hexdigest(),
                     'labels':list(LABELS),'rows':[{'pair_hashes':[text_key('Source'),text_key('Claim')],'logits':[1,2,3]}]}
            path.write_text(json.dumps(payload),encoding='utf-8')
            self.assertEqual(read_teacher_logits(path,data,rows),[[1,2,3]])
            with self.assertRaises(ValueError):read_teacher_logits(path,data,[{'context':'Changed','response':'Claim'}])
            data.write_text('changed source',encoding='utf-8')
            with self.assertRaises(ValueError):read_teacher_logits(path,data,rows)

    def test_guard_catches_new_false_block_and_false_pass(self):
        from train_nli import guard_regressions
        baseline = [{'index':0,'gold':'PASS','pass_probability':.8},
                    {'index':1,'gold':'BLOCK','pass_probability':.1}]
        changed = [{'index':0,'gold':'PASS','pass_probability':.4},
                   {'index':1,'gold':'BLOCK','pass_probability':.7}]
        self.assertEqual(guard_regressions(baseline, changed),[0,1])
        self.assertEqual(guard_regressions(baseline,baseline),[])

    def test_guard_allows_fixing_baseline_errors(self):
        from train_nli import guard_regressions
        old = [{'index':0,'gold':'PASS','pass_probability':.3}]
        new = [{'index':0,'gold':'PASS','pass_probability':.9}]
        self.assertEqual(guard_regressions(old,new),[])

    def test_guard_rejects_misaligned_data(self):
        from train_nli import guard_regressions
        row = {'index':0,'gold':'PASS','pass_probability':.8}
        with self.assertRaises(ValueError):guard_regressions([row],[])
        with self.assertRaises(ValueError):guard_regressions([row],[{**row,'index':1}])

    def test_reusing_candidate_requires_retention(self):
        import contextlib
        import io
        from unittest.mock import patch
        from train_nli import main
        arguments = ['train_nli.py', '--train', 'unused', '--validation', 'unused', '--test', 'unused',
                     '--reuse-candidate-checkpoint', '--no-save-candidates']
        with patch('sys.argv', arguments), contextlib.redirect_stderr(io.StringIO()), \
             self.assertRaises(SystemExit) as error:
            main()
        self.assertEqual(error.exception.code, 2)

    def test_ranking_pairs_preserve_context_and_source(self):
        from train_nli import role_ranking_pairs
        data = [{'group':'a', 'context':'Alex sold to Blair.', 'role_family':'sale', 'nli_label':label}
                for label in ('entailment','contradiction','neutral')]
        data += [{'group':'b', 'context':'Alex sold to Blair.', 'role_family':'sale', 'nli_label':'contradiction'},
                 {'group':'a', 'context':'Blair sold to Alex.', 'role_family':'sale', 'nli_label':'contradiction'}]
        self.assertEqual(role_ranking_pairs(data), [(0,1)])
        self.assertEqual(role_ranking_pairs(rows('a','General NLI evidence')), [])

    def test_ranking_gradients_reward_correct_order(self):
        import torch
        from train_nli import ranking_penalty
        positive = torch.tensor([.4], requires_grad=True)
        negative = torch.tensor([.7], requires_grad=True)
        loss = ranking_penalty(positive, negative)
        loss.backward()
        self.assertGreater(loss.item(), 0)
        self.assertLess(positive.grad.item(), 0)
        self.assertGreater(negative.grad.item(), 0)
        self.assertEqual(ranking_penalty(torch.tensor([.9]), torch.tensor([.1])).item(), 0)

    def test_threshold_search_uses_validation_recall_constraint(self):
        scores = [{'gold':'PASS','pass_probability':.8}, {'gold':'PASS','pass_probability':.9},
                  {'gold':'BLOCK','pass_probability':.6}, {'gold':'BLOCK','pass_probability':.2}]
        result = threshold_analysis(scores, 1.0, .4)
        self.assertIsNotNone(result['recommended'])
        self.assertEqual(result['recommended']['false_pass'], 0)
        self.assertEqual(result['recommended']['false_block'], 0)
        self.assertTrue(all(row['per_class']['BLOCK']['recall'] >= 1.0 for row in result['grid'] if row['eligible']))

    def test_empty_threshold_scores_rejected(self):
        with self.assertRaises(ValueError): threshold_analysis([], .7, .4)

    def test_no_gain_is_not_reported_as_a_recommendation(self):
        scores = [{'gold':'PASS','pass_probability':.9},{'gold':'BLOCK','pass_probability':.1}]
        self.assertIsNone(threshold_analysis(scores, 1.0, 1.0)['recommended'])

    def test_f1_gain_with_lower_block_recall_rejected(self):
        validation = {'guardrail': {'macro_f1': .49, 'per_class': {'BLOCK': {'recall': .61}}}}
        self.assertFalse(checkpoint_eligible(validation, .47, .685))

    def test_f1_gain_at_recall_floor_accepted(self):
        validation = {'guardrail': {'macro_f1': .476, 'per_class': {'BLOCK': {'recall': .685}}}}
        self.assertTrue(checkpoint_eligible(validation, .39, .685))

    def test_recall_gain_without_f1_gain_not_promoted(self):
        validation = {'guardrail': {'macro_f1': .40, 'per_class': {'BLOCK': {'recall': .9}}}}
        self.assertFalse(checkpoint_eligible(validation, .47, .685))

    def test_document_overlap_rejected(self):
        with self.assertRaisesRegex(ValueError, 'Source-document overlap'):
            audit_splits({'train': rows('lecture-1', 'Source A'), 'validation': rows('lecture-1', 'Source B')})

    def test_context_leakage_rejected_despite_renamed_group(self):
        with self.assertRaisesRegex(ValueError, 'Duplicate source context'):
            audit_splits({'train': rows('a', 'Source A'), 'validation': rows('b', ' source   a ')})

    def test_clean_splits_accepted(self):
        report = audit_splits({'train': rows('a', 'Source A'), 'validation': rows('b', 'Source B'), 'test': rows('c', 'Source C')})
        self.assertEqual(report['train']['labels']['neutral'], 1)

    def test_binary_label_not_silently_converted(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'data.jsonl'
            path.write_text(json.dumps({'group':'a', 'context':'Source', 'response':'Claim', 'label':1}), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'binary labels'):
                read_examples(path)

    def test_review_export_supports_explicit_nli_label(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'data.jsonl'
            path.write_text(json.dumps({'group':'a', 'context':'Source', 'response':'Claim', 'label':1, 'nli_label':'neutral'}), encoding='utf-8')
            self.assertEqual(read_examples(path)[0]['nli_label'], 'neutral')

    def test_metrics_count_both_error_types(self):
        result = classification_metrics(['PASS','PASS','BLOCK','BLOCK'], ['PASS','BLOCK','PASS','BLOCK'], ['PASS','BLOCK'])
        self.assertEqual(result['accuracy'], .5)
        self.assertEqual(result['macro_f1'], .5)
        self.assertEqual(result['per_class']['BLOCK']['recall'], .5)


if __name__ == '__main__': unittest.main()
