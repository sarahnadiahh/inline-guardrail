import unittest
from compare_list_normalization import preserve_list_markers


class ListNormalizationTests(unittest.TestCase):
    def test_preserves_numbers_negation_and_lines(self):
        text='9. Rules\n\uf0a7Entry\n\u2022Do not enter after 6 PM.\n3-4 visitors in 2022.\n10'
        actual=preserve_list_markers(text)
        self.assertIn('9. Rules\n- Entry\n- Do not enter after 6 PM.',actual)
        self.assertTrue(actual.endswith('3-4 visitors in 2022.\n10'))

    def test_unknown_font_symbols_are_not_silently_deleted(self):
        self.assertEqual(preserve_list_markers('Value \ue111 5 \ufffd'),'Value \ue111 5 \ufffd')

    def test_plain_text_is_unchanged(self):
        text='Aisha visited Paris in 2022.\nHer current residence is unknown.'
        self.assertEqual(preserve_list_markers(text),text)


if __name__=='__main__':unittest.main()
