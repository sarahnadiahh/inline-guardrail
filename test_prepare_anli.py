import unittest
from prepare_anli import convert, disjoint_splits, balanced_subset


class ANLITests(unittest.TestCase):
    def test_official_archive_context_field_is_supported(self):
        row = convert({'context':'Official archive source','hypothesis':'Claim','label':'n'}, 'train_r1')
        self.assertEqual(row['context'], 'Official archive source')
        self.assertEqual(row['nli_label'], 'neutral')

    def test_semantic_label_mapping_does_not_reuse_model_numeric_order(self):
        for source, expected in [('e','entailment'),('n','neutral'),('c','contradiction')]:
            self.assertEqual(convert({'premise':'Source','hypothesis':'Claim','label':source}, 'train_r1')['nli_label'], expected)

    def test_overlap_dropped_without_moving_published_test_rows_into_train(self):
        def row(context): return {'context':context,'response':'Claim','nli_label':'entailment'}
        result, counts = disjoint_splits({'train':[row('Shared'),row('Train')], 'validation':[row('Shared'),row('Dev')], 'test':[row('Shared')]})
        self.assertEqual([r['context'] for r in result['train']], ['Train'])
        self.assertEqual([r['context'] for r in result['validation']], ['Dev'])
        self.assertEqual(counts['train'],1)

    def test_sampling_balanced_and_reproducible_without_truncation(self):
        rows = [{'context':str(i),'response':'Claim','nli_label':label} for label in ('entailment','contradiction','neutral') for i in range(5)]
        tokenizer = lambda context,response,truncation: {'input_ids':[1,2,3]}
        first,_ = balanced_subset(rows,6,tokenizer,42)
        second,_ = balanced_subset(rows,6,tokenizer,42)
        self.assertEqual(first,second)
        self.assertTrue(all(sum(r['nli_label']==label for r in first)==2 for label in ('entailment','contradiction','neutral')))


if __name__ == '__main__': unittest.main()
