from collections import Counter
import unittest
from prepare_deberta_voice_data import generate, templates
from train_nli import text_key


class VoiceDataTests(unittest.TestCase):
    def test_balance_unique_pairs_and_template_counts(self):
        rows=generate()
        self.assertEqual(len(rows),288)
        self.assertEqual(Counter(r['nli_label'] for r in rows),
                         {'entailment':96,'contradiction':96,'neutral':96})
        self.assertEqual(len({(text_key(r['context']),text_key(r['response'])) for r in rows}),288)
        self.assertEqual(len({r['template_key'] for r in rows}),36)
        self.assertTrue(all(not r['human_reviewed'] for r in rows))

    def test_sale_contains_targeted_passive_and_role_negative(self):
        context,positive,negative,unknown=templates('sale','Adrian','Beatrice','keyboard','24','twenty-four')[0]
        self.assertIn('Adrian sold',context)
        self.assertIn('bought by Beatrice from Adrian',positive)
        self.assertIn('bought by Adrian from Beatrice',negative)
        self.assertIn('credit card',unknown)
        self.assertNotIn('credit card',context)

    def test_delivery_does_not_assume_sent_means_received(self):
        for context,_,_,_ in templates('delivery','Adrian','Beatrice','keyboard','24','twenty-four'):
            self.assertTrue('arrived' in context or 'delivered' in context)


if __name__=='__main__':
    unittest.main()
