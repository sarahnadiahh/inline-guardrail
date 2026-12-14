import unittest
from prepare_paws_review import sample


class PawsReviewTests(unittest.TestCase):
    def test_balanced_sampling_deduplicates_reverse_pairs(self):
        rows = [{'sentence1':'A','sentence2':'B','label':1},
                {'sentence1':'B','sentence2':'A','label':1},
                {'sentence1':'C','sentence2':'D','label':0}]
        result = sample(rows,1,42)
        self.assertEqual(len(result),2)
        self.assertEqual(sorted(r['label'] for r in result),[0,1])

    def test_insufficient_balanced_pool_rejected(self):
        with self.assertRaises(ValueError):
            sample([{'sentence1':'A','sentence2':'B','label':1}],1,42)


if __name__ == '__main__':
    unittest.main()
