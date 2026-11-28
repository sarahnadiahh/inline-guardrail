import json
from pathlib import Path
import tempfile
import unittest
from compare_verifiers import load_pairs, metrics


class ComparisonTests(unittest.TestCase):
    def test_calibrated_threshold_changes_error_counts(self):
        rows = [{'label':0}, {'label':1}]
        self.assertEqual(metrics(rows, [.8,.52])['false_pass'], 1)
        self.assertEqual(metrics(rows, [.8,.52], .55)['false_pass'], 0)
        self.assertEqual(metrics(rows, [.55,.1], .55)['false_block'], 0)
        with self.assertRaises(ValueError):
            metrics(rows, [.8,.52], 1.1)

    def test_binary_and_three_class_labels_read_semantically(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'data.jsonl'
            rows = [{'context':'Source','response':'Claim','nli_label':label} for label in ('entailment','neutral','contradiction')]
            path.write_text('\n'.join(json.dumps(r) for r in rows), encoding='utf-8')
            self.assertEqual([r['label'] for r in load_pairs(path)], [0,1,1])

    def test_error_types_are_not_confused(self):
        rows = [{'label':0},{'label':0},{'label':1},{'label':1}]
        result = metrics(rows,[.9,.1,.8,.2])
        self.assertEqual(result['false_pass'],1)
        self.assertEqual(result['false_block'],1)
        self.assertEqual(result['macro_f1'],.5)


if __name__ == '__main__': unittest.main()
