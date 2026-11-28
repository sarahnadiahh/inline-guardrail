"""Checks the serving decision rule without loading model weights."""
import unittest

from app import guardrail_probabilities, nli_label_order
from evaluate_semantics import cases


class DecisionTests(unittest.TestCase):
    def test_optimized_deberta_preserves_nli_probability_mapping(self):
        supported,blocked=guardrail_probabilities([.1,.6,.3],'nli-deberta-finetuned-onnx')
        self.assertAlmostEqual(supported,.6)
        self.assertAlmostEqual(blocked,.4)

    def test_finetuned_deberta_keeps_nli_class_order(self):
        supported,blocked=guardrail_probabilities([.1,.2,.7],'nli-deberta-finetuned')
        self.assertAlmostEqual(supported,.2)
        self.assertAlmostEqual(blocked,.8)

    def test_deberta_keeps_neutral_in_block_score(self):
        supported, blocked = guardrail_probabilities([.2,.1,.7], 'nli-deberta')
        self.assertAlmostEqual(supported, .1)
        self.assertAlmostEqual(blocked, .9)

    def test_wanli_mapping_preserves_neutral_as_block(self):
        supported, blocked = guardrail_probabilities([.1, .3, .6], 'nli-wanli-int8')
        self.assertAlmostEqual(supported, .3)
        self.assertAlmostEqual(blocked, .7)

    def test_finetuned_int8_uses_nli_probability_order(self):
        self.assertEqual(guardrail_probabilities([.2, .5, .3], 'nli-finetuned-int8'), (.5, .5))

    def test_serving_honors_calibrated_threshold(self):
        from unittest.mock import patch
        import numpy as np
        import app
        for support, expected in ((.54, 'BLOCK'), (.56, 'PASS')):
            logits = np.log(np.array([[(1-support)/2, support, (1-support)/2]]))
            with patch.object(app, 'PASS_THRESHOLD', .55), patch.object(app, 'EXPECTED_CLASSES', 3), \
                 patch.object(app, 'MODEL_MODE', 'nli-finetuned-int8'), \
                 patch.object(app, 'model_is_ready', return_value=True), \
                 patch.object(app, 'run_inference', return_value=logits):
                result = app.verify_claim(app.GuardrailRequest(context='Source', response='Claim'))
                self.assertEqual(result.verdict, expected)

    def test_finetuned_mapping_still_blocks_neutral(self):
        supported, blocked = guardrail_probabilities([.1, .3, .6], 'nli-finetuned')
        self.assertAlmostEqual(supported, .3)
        self.assertAlmostEqual(blocked, .7)

    def test_checkpoint_label_order_is_read_from_config(self):
        self.assertEqual(nli_label_order({'0':'entailment','1':'neutral','2':'contradiction'}), [2,0,1])

    def test_binary_head_cannot_be_used_as_new_nli_checkpoint(self):
        with self.assertRaises(RuntimeError):
            nli_label_order({0:'LABEL_0',1:'LABEL_1'})

    def test_neutral_is_not_discarded(self):
        supported, blocked = guardrail_probabilities([0.1, 0.3, 0.6], "nli")
        self.assertAlmostEqual(supported, 0.3)
        self.assertAlmostEqual(blocked, 0.7)
        self.assertGreater(blocked, supported)

    def test_entailment_passes(self):
        supported, blocked = guardrail_probabilities([0.05, 0.9, 0.05], "nli")
        self.assertGreater(supported, blocked)

    def test_binary_mapping_unchanged(self):
        self.assertEqual(guardrail_probabilities([0.8, 0.2], "binary"), (0.8, 0.2))

    def test_fast_nli_mapping(self):
        self.assertEqual(guardrail_probabilities([0.1, 0.6, 0.3], "nli-fast"),
                         guardrail_probabilities([0.1, 0.6, 0.3], "nli"))

    def test_suite_has_balanced_labels(self):
        examples = cases()
        self.assertEqual(len(examples), 36)
        self.assertEqual(sum(row["label"] for row in examples), 18)


if __name__ == "__main__":
    unittest.main()
