"""Contract checks for actual /predict scoring, without loading model weights."""
import unittest
from unittest.mock import patch

import numpy as np
import app


class FakeTokenizer:
    def __call__(self, *args, **kwargs):
        return {'input_ids': np.ones((1, 8), dtype=np.int64),
                'attention_mask': np.ones((1, 8), dtype=np.int64)}


class FakeSession:
    def __init__(self, probabilities):
        self.logits = np.log(np.array([probabilities], dtype=np.float64))

    def run(self, *args):
        return [self.logits]


class NLIOutputMappingTests(unittest.TestCase):
    def check_prediction(self, probabilities, verdict, pass_probability):
        with patch.dict(app.state, {
            'tokenizer': FakeTokenizer(), 'session': FakeSession(probabilities),
            'valid_inputs': {'input_ids', 'attention_mask'},
            'dynamic_seq': True, 'max_seq_len': 512,
        }, clear=True):
            result = app.predict(app.PredictRequest(context='Reference', response='Claim'))
        self.assertEqual(result.verdict, verdict)
        self.assertAlmostEqual(result.pass_probability, pass_probability, places=4)
        self.assertAlmostEqual(result.pass_probability + result.block_probability, 1, places=4)
        expected_confidence = pass_probability if verdict == 'PASS' else 1-pass_probability
        self.assertAlmostEqual(result.confidence, expected_confidence, places=4)

    def test_entailment_passes(self):
        self.check_prediction([.1, .8, .1], 'PASS', .8)

    def test_contradiction_blocks(self):
        self.check_prediction([.9, .05, .05], 'BLOCK', .05)

    def test_neutral_blocks_instead_of_being_discarded(self):
        self.check_prediction([.05, .1, .85], 'BLOCK', .1)

    def test_entailment_argmax_is_not_enough_to_pass(self):
        self.check_prediction([.3, .4, .3], 'BLOCK', .4)

    def test_threshold_boundary_passes(self):
        self.check_prediction([.25, .5, .25], 'PASS', .5)

    def test_binary_or_invalid_outputs_are_rejected(self):
        for probabilities in ([.8, .2], [.1, float('nan'), .9]):
            with self.assertRaises(ValueError):
                app.guardrail_probabilities(probabilities)


if __name__ == '__main__':
    unittest.main()
