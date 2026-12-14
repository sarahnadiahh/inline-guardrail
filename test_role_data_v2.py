from collections import Counter
import unittest
from prepare_role_data_v2 import training_rows, variants
from prepare_role_data import make_roles
from train_nli import audit_splits


class RoleV2Tests(unittest.TestCase):
    def test_counts_labels_and_all_syntax_variants(self):
        rows=training_rows()
        self.assertEqual(len(rows),576)
        self.assertEqual(Counter(r['nli_label'] for r in rows), {'entailment':192,'contradiction':192,'neutral':192})
        self.assertEqual(set(r['template_variant'] for r in rows), {0,1,2,3})

    def test_development_contexts_stay_disjoint(self):
        audit_splits({'train':training_rows(),'validation':make_roles('validation',6,43)})

    def test_same_scenario_variants_keep_one_group(self):
        rows=[r for r in training_rows() if r['group']=='role-v2-train-sale-0']
        self.assertEqual(len(rows),12)
        self.assertEqual(len(set(r['context'] for r in rows)),4)

    def test_passive_sale_does_not_reverse_correct_actor(self):
        source,positive,negative=variants('sale','Alex','Blair','camera')[1]
        self.assertIn('purchased by Blair from Alex',source)
        self.assertIn('Alex sold the camera to Blair',positive)
        self.assertIn('Blair sold the camera to Alex',negative)


if __name__=='__main__':unittest.main()
