import csv
from pathlib import Path
import tempfile
import unittest

from evaluate_new_pdf_workflow import reviewed_cases


class ReviewGateTests(unittest.TestCase):
    def load(self, **changes):
        row = {'id':'case-1', 'human_reviewed':'TRUE', 'extraction_ok':'TRUE',
               'evidence_confirmed':'TRUE', 'nli_label':'neutral',
               'reference_pages':'2;3', 'exclude':'FALSE', 'notes':''}
        row.update(changes)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            with (path/'review.csv').open('w',encoding='utf-8-sig',newline='') as stream:
                writer=csv.DictWriter(stream,fieldnames=list(row))
                writer.writeheader();writer.writerow(row)
            return reviewed_cases(path)

    def test_unconfirmed_fields_prevent_scoring(self):
        for flag in ('human_reviewed','extraction_ok','evidence_confirmed'):
            with self.subTest(flag=flag), self.assertRaises(ValueError):
                self.load(**{flag:''})

    def test_neutral_maps_to_block_and_alternate_pages_are_preserved(self):
        row=self.load()[0]
        self.assertEqual(row['expected'],'BLOCK')
        self.assertEqual(row['reference_pages'],[2,3])

    def test_entailment_maps_to_pass(self):
        self.assertEqual(self.load(nli_label='entailment')[0]['expected'],'PASS')

    def test_exclusion_requires_reason(self):
        with self.assertRaisesRegex(ValueError,'reason'):
            self.load(exclude='TRUE')


if __name__=='__main__':
    unittest.main()
