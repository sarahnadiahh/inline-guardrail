import unittest
from unittest.mock import Mock

from pdf_evidence import (acronym_passages, chunks_for_pages, normalize_slide_text,
                          slide_body, check_pdf_answer, retrieve, topic_words, normalize_acronym_claim)
from pydantic import BaseModel


class Pair(BaseModel):
    context: str
    response: str


WIMP = 'GUI: WIMP Interface\n\uf0a7WIMP interface\n\u2022Windows\n\u2022Icons\n\u2022Menus\n\u2022Pointing Device'


class SlideExtractionTests(unittest.TestCase):
    def test_narrative_window_retains_heading_and_pronoun_context(self):
        text = ('Introductory material.\n1. Alex Lee (1980-2020)\n'
                'Alex and Sam were born in the same year in Germany. '
                'They both wrote music and lost their eyesight late in life. '
                'Their careers differed.\n2. Morgan Green (1970-2022)\n'
                'Morgan was a violinist and worked as a teacher.')
        chunks = chunks_for_pages([{'page': 2, 'text': text}])
        windows = [c for c in chunks if c.get('passage_kind') == 'sentence_window']
        self.assertTrue(any('Alex Lee (1980-2020)' in c['excerpt'] and
                            'They both wrote music' in c['excerpt'] for c in windows))
        for c in chunks:
            self.assertIn(c['excerpt'], text)
            self.assertEqual(c['page'], 2)
        for c in windows:
            self.assertFalse('Alex Lee' in c['excerpt'] and 'Morgan Green' in c['excerpt'])

    def test_section_retrieval_retains_facts_past_old_word_boundary(self):
        text = ('2. Morgan Green (1678-1741)\nMorgan was an Italian Baroque composer and violinist. '
                + 'He wrote music for audiences and worked with musicians. ' * 8
                + 'He was a priest and composed The Four Seasons.\n'
                '3. Another Composer (1681-1767)\nAnother composer wrote chamber music.')
        candidates = retrieve(chunks_for_pages([{'page': 3, 'text': text}]),
                              'Morgan Green was an Italian Baroque composer, violinist and priest who composed The Four Seasons.')
        self.assertTrue(any('Morgan Green' in c['excerpt'] and 'He was a priest' in c['excerpt']
                            and 'The Four Seasons' in c['excerpt'] for c in candidates))
        self.assertTrue(all(c['excerpt'] in text for c in candidates))

    def test_narrative_sections_never_cross_pdf_pages(self):
        pages = [{'page': 1, 'text': '1. Alex Lee (1980-2020)\nAlex composed music. He never played the violin.'},
                 {'page': 2, 'text': '2. Morgan Green (1970-2022)\nMorgan played the violin. She was a teacher.'}]
        for c in chunks_for_pages(pages):
            self.assertIn(c['excerpt'], pages[c['page'] - 1]['text'])
            if 'Alex' in c['excerpt'] and 'violin' in c['excerpt']:
                self.assertIn('never', c['excerpt'])

    def test_generator_wording_normalizes_to_same_relation(self):
        variants = ['In a WIMP interface, M stands for Menus.',
                    'In WIMP, M means Menus.',
                    'M in WIMP stands for Menus.',
                    'The letter M in the acronym WIMP represents Menus.',
                    "WIMP's M denotes Menus.",
                    'M refers to Menus in the WIMP interface.',
                    'In the WIMP acronym, the letter M represents Menus.']
        expected = 'The letter M in the acronym WIMP represents Menus.'
        for variant in variants:
            self.assertEqual(normalize_acronym_claim(variant), expected, variant)
        self.assertEqual(normalize_acronym_claim(expected), expected)

    def test_normalization_generic_acronyms_not_wimp_specific(self):
        self.assertEqual(normalize_acronym_claim('In an ABC acronym, B stands for Beta.'),
                         'The letter B in the acronym ABC represents Beta.')

    def test_wrong_meaning_and_negation_preserved_during_normalization(self):
        self.assertEqual(normalize_acronym_claim('In a WIMP interface, M stands for Microphones.'),
                         'The letter M in the acronym WIMP represents Microphones.')
        self.assertEqual(normalize_acronym_claim('In a WIMP interface, M does not stand for Menus.'),
                         'The letter M in the acronym WIMP does not represent Menus.')

    def test_unknown_qualifiers_and_extra_assertions_stay_verbatim(self):
        for claim in ['In a WIMP interface, M usually stands for Menus.',
                      'In a WIMP interface, M may mean Menus.',
                      'In a WIMP interface, M stands for Menus and Microphones.',
                      'In a WIMP interface, M stands for Menus, and P stands for Printers.',
                      'In a WIMP interface, M stands for exactly 2 Menus.',
                      'In a WIMP interface, M stands for Menus only.']:
            self.assertEqual(normalize_acronym_claim(claim), claim)

    def test_original_statement_kept_when_classifier_sees_equivalent_relation(self):
        claim = 'In a WIMP interface, M stands for Menus.'
        seen = []
        def verify(pair):
            seen.append(pair.response)
            result = Mock()
            result.model_dump.return_value = {'verdict': 'BLOCK', 'pass_probability': .1}
            return result
        result = check_pdf_answer(b'', claim, '', verify, Pair, Mock(),
                                  pages=[{'page': 8, 'text': WIMP}], structured_claims=[claim])
        self.assertEqual(result['verdict'], 'BLOCK')
        self.assertEqual(result['checks'][0]['statement'], claim)
        self.assertTrue(all(s == 'The letter M in the acronym WIMP represents Menus.' for s in seen))

    def test_plural_topic_matches_singular_source_without_rewriting_claim(self):
        chunks = chunks_for_pages([{'page': 8, 'text': WIMP}])
        claim = 'A WIMP interface includes Pointing Devices.'
        found = retrieve(chunks, claim)
        self.assertTrue(found)
        self.assertTrue(found[0]['direct_topic_match'])
        self.assertEqual(found[0]['page'], 8)
        seen = []
        def verify(pair):
            seen.append(pair.response)
            result = Mock()
            result.model_dump.return_value = {'verdict': 'BLOCK', 'pass_probability': .1}
            return result
        check_pdf_answer(b'', claim, '', verify, Pair, Mock(), pages=[{'page': 8, 'text': WIMP}])
        self.assertTrue(seen)
        self.assertTrue(all(s == claim for s in seen))

    def test_plural_matching_generalizes_to_other_topics(self):
        for singular, plural in [('device', 'devices'), ('menu', 'menus'), ('window', 'windows'),
                                 ('interface', 'interfaces'), ('box', 'boxes'), ('class', 'classes')]:
            self.assertEqual(topic_words(singular), topic_words(plural))
        for word in ['analysis', 'status', 'news', 'species']:
            self.assertEqual(topic_words(word), [word])

    def test_plural_matching_does_not_create_support_or_retrieve_other_objects(self):
        chunks = chunks_for_pages([{'page': 8, 'text': WIMP}])
        self.assertEqual(retrieve(chunks, 'A WIMP interface includes Printers.'), [])
        verify = Mock()
        verify.return_value.model_dump.return_value = {'verdict': 'BLOCK', 'pass_probability': .1}
        result = check_pdf_answer(b'', 'A WIMP interface includes Pointing Devices.', '', verify,
                                  Pair, Mock(), pages=[{'page': 8, 'text': WIMP}])
        self.assertEqual(result['verdict'], 'BLOCK')

    def test_letter_claim_retrieves_its_source_relation_even_when_claim_is_wrong(self):
        chunks = chunks_for_pages([{'page': 8, 'text': WIMP}])
        for claim in ['I in WIMP stands for Icons.', 'I in WIMP stands for Windows.',
                      'I in WIMP does not stand for Icons.']:
            found = retrieve(chunks, claim)
            self.assertTrue(found)
            self.assertTrue(all(c.get('letter') == 'I' for c in found))
            self.assertTrue(all('represents Icons.' in c['model_text'] for c in found))

    def test_letter_without_source_mapping_keeps_normal_retrieval(self):
        raw = [{'page': 1, 'excerpt': 'The letter I in WIMP refers to Icons.'}]
        self.assertTrue(retrieve(raw, 'I in WIMP stands for Icons.'))

    def test_letter_relations_are_built_from_source_before_any_question(self):
        chunks = chunks_for_pages([{'page': 8, 'text': WIMP}])
        letters = [c for c in chunks if c.get('passage_kind') == 'acronym_letter']
        self.assertEqual(len(letters), 4)
        self.assertIn('The letter I in the acronym WIMP represents Icons.', [c['model_text'] for c in letters])
        self.assertTrue(all(c['excerpt'] in WIMP for c in letters))

    def test_repeated_letters_do_not_get_ambiguous_letter_relations(self):
        chunks = chunks_for_pages([{'page': 1, 'text': 'AA\n\u2022Alpha\n\u2022Another'}])
        self.assertFalse(any(c.get('passage_kind') == 'acronym_letter' for c in chunks))

    def test_exact_initials_list_has_explicit_traceable_model_input(self):
        candidates = list(acronym_passages(WIMP))
        self.assertEqual(len(candidates), 1)
        passage = candidates[0]
        self.assertEqual(passage['model_text'],
                         'WIMP stands for Windows, Icons, Menus, and Pointing Device.')
        self.assertIn(passage['excerpt'], WIMP)

    def test_generic_acronym_not_specific_to_example(self):
        passage = list(acronym_passages('ABC\n\u2022Alpha\n\u2022Beta\n\u2022Charlie'))[0]
        self.assertEqual(passage['model_text'], 'ABC stands for Alpha, Beta, and Charlie.')

    def test_mismatching_missing_or_extra_items_not_completed_from_knowledge(self):
        for text in [WIMP.replace('Menus', 'Microphones'), WIMP.replace('Pointing Device', 'Printers'),
                     WIMP.replace('\n\u2022Pointing Device', ''), WIMP + '\n\u2022Other']:
            # Microphones/Printers have matching initials: retain literal values,
            # never substitute the conventional expansion.
            found = list(acronym_passages(text))
            if found:
                self.assertNotEqual(found[0]['model_text'],
                                    'WIMP stands for Windows, Icons, Menus, and Pointing Device.')

    def test_negation_and_qualifiers_never_silently_disappear(self):
        for text in [WIMP.replace('Menus', 'Not Menus'), WIMP + '\n\u2022Not required',
                     WIMP + '\n\u2022' + '5 other items',
                     WIMP.replace('Windows', 'Windows only'), 'Not WIMP\n\u2022Windows\n\u2022Icons\n\u2022Menus\n\u2022Pointing Device']:
            self.assertEqual(list(acronym_passages(text)), [])

    def test_ligatures_fixed_without_changing_numbers_or_negation(self):
        self.assertEqual(normalize_slide_text('A \ufb01le must not exceed 10 m\u00b2 or 1.5 GB.'),
                         'A file must not exceed 10 m\u00b2 or 1.5 GB.')

    def test_headers_and_footer_removed_only_with_document_evidence(self):
        pages = [{'page': i, 'text': f'9. Prototyping\nTopic {i}\nThe fee is 20 dollars, not 30.\n{i}'} for i in range(1, 4)]
        self.assertEqual(slide_body(pages[0], pages), 'Topic 1\nThe fee is 20 dollars, not 30.')
        self.assertTrue(pages[0]['text'].startswith('9. Prototyping'))
        single = {'page': 3, 'text': '3. Results\nThere are exactly 3 groups.\n3'}
        self.assertEqual(slide_body(single, [single]), single['text'])

    def test_internal_page_numbers_retained(self):
        pages = [{'page': i, 'text': f'9. Topic\nThere are 3 groups.\n3\nNext statement.\n{i}'} for i in range(1, 4)]
        self.assertIn('\n3\n', slide_body(pages[0], pages))

    def test_source_and_transformation_exposed_but_classifier_decides(self):
        verify = Mock()
        verify.return_value.model_dump.return_value = {'verdict': 'BLOCK', 'pass_probability': .1}
        result = check_pdf_answer(b'', 'WIMP stands for Windows, Icons, Menus, and Pointing Device.', '',
                                  verify, Pair, Mock(), pages=[{'page': 8, 'text': WIMP}])
        self.assertEqual(result['verdict'], 'BLOCK')
        evidence = [e for e in result['checks'][0]['evidence'] if e.get('passage_kind') == 'acronym_list']
        self.assertTrue(evidence)
        self.assertIn(evidence[0]['excerpt'], WIMP)
        self.assertEqual(evidence[0]['model_context'], evidence[0]['model_text'])


if __name__ == '__main__':
    unittest.main()
