import unittest
from train_nli import resolve_context_contrasts,context_contrast_penalty


class ContextContrastTests(unittest.TestCase):
    def setUp(self):
        self.rows=[{'context':context,'response':'Identical claim.','group':'training-group','nli_label':label}
            for context,label in [('Supporting evidence.','entailment'),('Opposite evidence.','contradiction'),('Unspecified evidence.','neutral')]]

    def test_complete_triplet_order_is_semantic_not_file_order(self):
        shuffled=[self.rows[2],self.rows[0],self.rows[1]]
        self.assertEqual(resolve_context_contrasts(shuffled,shuffled),[(1,2,0)])

    def test_missing_class_or_changed_claim_is_rejected(self):
        with self.assertRaises(ValueError):resolve_context_contrasts(self.rows,self.rows[:2])
        changed=[dict(r) for r in self.rows];changed[1]['response']='Different claim.'
        with self.assertRaises(ValueError):resolve_context_contrasts(changed,changed)

    def test_nontraining_context_is_rejected(self):
        changed=[dict(r) for r in self.rows];changed[0]['context']='A validation example.'
        with self.assertRaises(ValueError):resolve_context_contrasts(self.rows,changed)

    def test_margin_gradient_rewards_support_and_penalizes_wrong_contexts(self):
        import torch
        scores=torch.tensor([.2,.8,.7],requires_grad=True)
        loss=context_contrast_penalty(scores);loss.backward()
        self.assertLess(float(scores.grad[0]),0)
        self.assertTrue(all(float(x)>0 for x in scores.grad[1:]))
        self.assertEqual(float(context_contrast_penalty(torch.tensor([.9,.1,.1]))),0)


if __name__=='__main__':unittest.main()
