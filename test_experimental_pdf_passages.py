import unittest
from experimental_pdf_passages import boundary_candidates


class BoundaryCandidatesTests(unittest.TestCase):
    def test_literal_offsets_and_page(self):
        text='Heading\n\nElena recorded the results in her notebook. She later published the results with her team.'
        rows=boundary_candidates([dict(page=7,text=text)])
        self.assertTrue(rows)
        for row in rows:
            self.assertEqual(row['page'],7)
            self.assertEqual(row['excerpt'],text[row['source_start']:row['source_end']])
        self.assertTrue(any('notebook. She' in r['excerpt'] for r in rows))

    def test_never_slices_an_oversized_sentence(self):
        text=' '.join(['word']*160)+'.'
        rows=boundary_candidates([dict(page=1,text=text)],max_words=20)
        self.assertEqual(len(rows),1)
        self.assertEqual(rows[0]['excerpt'],text)

    def test_empty_pages(self):
        self.assertEqual(boundary_candidates([dict(page=1,text='')]),[])


if __name__=='__main__':unittest.main()
