import unittest
from apply_paws_audit import resolve_action


class AuditTests(unittest.TestCase):
    def review(self, **changes):
        return {'id':'x','audit_reviewed':'TRUE','review_action':'correct',
                'nli_label':'entailment','review_notes':'neutral',**changes}

    def test_explicit_note_correction(self):
        self.assertEqual(resolve_action({'nli_label':'entailment'},self.review()),'neutral')

    def test_edited_label_correction(self):
        review=self.review(nli_label='contradiction',review_notes='')
        self.assertEqual(resolve_action({'nli_label':'entailment'},review),'contradiction')

    def test_keep_and_exclude(self):
        old={'nli_label':'entailment'}
        self.assertEqual(resolve_action(old,self.review(review_action='keep',review_notes='')),'entailment')
        self.assertIsNone(resolve_action(old,self.review(review_action='exclude')))

    def test_ambiguous_and_conflicting_edits_rejected(self):
        old={'nli_label':'entailment'}
        for review in (self.review(review_notes='maybe neutral'),self.review(audit_reviewed='FALSE'),
                       self.review(nli_label='contradiction',review_notes='neutral')):
            with self.assertRaises(ValueError):resolve_action(old,review)


if __name__=='__main__':
    unittest.main()
