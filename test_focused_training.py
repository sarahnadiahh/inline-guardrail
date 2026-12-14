import unittest
from train_nli import resolve_focus_indices,focus_batch_indices


class FocusedTrainingTests(unittest.TestCase):
    def setUp(self):
        self.row={'context':'A reference.','response':'A claim.','nli_label':'neutral','group':'training-a'}

    def test_only_exact_existing_training_pairs_are_allowed(self):
        self.assertEqual(resolve_focus_indices([self.row],[self.row]),[0])
        with self.assertRaises(ValueError):
            resolve_focus_indices([self.row],[{**self.row,'context':'Held-out reference.'}])

    def test_labels_and_groups_cannot_be_reassigned(self):
        for changes in [{'nli_label':'entailment'},{'group':'validation-group'}]:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                resolve_focus_indices([self.row],[{**self.row,**changes}])

    def test_duplicate_and_empty_focus_sets_are_rejected(self):
        for rows in [[],[self.row,self.row]]:
            with self.assertRaises(ValueError):resolve_focus_indices([self.row],rows)

    def test_focus_batches_cycle_through_all_selected_training_rows(self):
        order=[6,2,9,7,4,1]
        batches=[focus_batch_indices(order,i,4) for i in range(3)]
        self.assertEqual(batches,[[6,2,9,7],[4,1,6,2],[9,7,4,1]])
        self.assertTrue(all(sum(batch.count(i) for batch in batches)==2 for i in order))


if __name__=='__main__':unittest.main()
