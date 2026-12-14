import unittest
from prepare_wanli_hans import components, convert_hans


class PreparationTests(unittest.TestCase):
    def test_seed_and_premise_connections_remain_together(self):
        rows = [{'premise':p, 'pairID':s, 'gold':'entailment'} for p,s in
                [('A','1'), ('B','1'), ('B','2'), ('C','2'), ('D','3')]]
        groups = components(rows)
        self.assertEqual(len(set(groups[:4])), 1)
        self.assertNotEqual(groups[0], groups[4])

    def test_hans_negative_is_binary_not_contradiction(self):
        row = convert_hans({'gold_label':'non-entailment','sentence1':'A','sentence2':'B',
                            'subcase':'swap','heuristic':'overlap','pairID':'1'})
        self.assertEqual(row['label'],1)
        self.assertNotIn('nli_label', row)


if __name__ == '__main__':
    unittest.main()
