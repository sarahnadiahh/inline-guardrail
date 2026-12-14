import unittest
from compare_passage_construction import clean_structure,repeated_headers


class StructureTests(unittest.TestCase):
    def test_body_date_and_uncertainty_are_unchanged(self):
        source='9. History\nFounded in 1862. The next event may occur in June.\n12'
        cleaned=clean_structure(source,12,{'9. History'})
        self.assertIn('Founded in 1862.',cleaned)
        self.assertIn('may occur in June.',cleaned)

    def test_body_numbers_negation_and_heading_words_are_preserved(self):
        source='9. Topic\nVisitors may not enter after 6 PM.\nThe fee is 20 dollars.\n10'
        self.assertEqual(clean_structure(source,10,{'9. Topic'}),
                         'Topic\nVisitors may not enter after 6 PM.\nThe fee is 20 dollars.')

    def test_unrecognized_heading_and_body_page_number_remain(self):
        source='3. Results\nThere are exactly 3 groups.\n3\nThe study lasted 5 years.'
        self.assertEqual(clean_structure(source,3,set()),source)

    def test_only_repeated_first_line_headers_are_detected(self):
        pages=[{'page':i,'text':f'9. Topic\nDifferent text {i}'} for i in range(1,4)]
        self.assertEqual(repeated_headers(pages),{'9. Topic'})
        self.assertEqual(repeated_headers([{'page':1,'text':'9. Topic\nBody'}]),set())


if __name__=='__main__':unittest.main()
