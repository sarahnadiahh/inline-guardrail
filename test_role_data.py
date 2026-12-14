import unittest
from prepare_role_data import make_roles, role_triplet, TRAIN_NAMES, VALIDATION_NAMES
from train_nli import audit_splits


class RoleDataTests(unittest.TestCase):
    def test_disjoint_splits_and_balanced_labels(self):
        splits={name:make_roles(name,4,seed) for name,seed in [('train',42),('validation',43),('challenge',44)]}
        report=audit_splits(splits)
        self.assertEqual(report['train']['examples'],48)
        self.assertEqual(report['train']['labels']['contradiction'],16)
        self.assertFalse(set(TRAIN_NAMES)&set(VALIDATION_NAMES))

    def test_opposite_roles_change_actors_not_label_specific_boilerplate(self):
        source,pairs=role_triplet('sale','Alex','Blair','camera')
        self.assertIn('Alex sold a camera to Blair',source)
        self.assertEqual(pairs[0],('In that sale, Blair bought the camera from Alex.','entailment'))
        self.assertEqual(pairs[1],('In that sale, Alex bought the camera from Blair.','contradiction'))

    def test_sent_does_not_imply_received_without_delivery(self):
        source,pairs=role_triplet('shipment','Alex','Blair','camera')
        self.assertIn('delivered to Blair',source)
        self.assertIn('Blair received',pairs[0][0])

    def test_generated_examples_are_not_misrepresented_as_human_reviewed(self):
        rows=make_roles('train',2,42)
        self.assertTrue(all(row['human_reviewed'] is False for row in rows))
        self.assertEqual(rows,make_roles('train',2,42))


if __name__=='__main__':unittest.main()
