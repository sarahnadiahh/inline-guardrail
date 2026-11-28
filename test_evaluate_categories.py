import unittest
from evaluate_categories import summarize


class CategoryTests(unittest.TestCase):
    def test_categories_keep_error_directions_and_threshold(self):
        report = {'results': [
            {'category': 'roles', 'label': 0, 'models': {'candidate': {'pass_probability': .54}}},
            {'category': 'roles', 'label': 1, 'models': {'candidate': {'pass_probability': .8}}},
            {'category': 'negation', 'label': 0, 'models': {'candidate': {'pass_probability': .9}}}]}
        result = summarize(report, 'candidate', .55)
        self.assertEqual(result['categories']['roles']['false_pass'], 1)
        self.assertEqual(result['categories']['roles']['false_block'], 1)
        self.assertEqual(result['categories']['negation']['accuracy'], 1)
        self.assertEqual(result['overall']['false_block'], 1)
        self.assertAlmostEqual(result['overall']['accuracy'], 1/3)


if __name__ == '__main__':
    unittest.main()
