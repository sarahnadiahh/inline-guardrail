"""Checks the serving decision rule without loading model weights."""
import unittest

from app import guardrail_probabilities
from evaluate_semantics import cases


class DecisionTests(unittest.TestCase):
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
