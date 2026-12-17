"""Cross-format passage tests; fixtures are synthetic, not answer-specific rules."""
import unittest

from evidence_passages import sentence_spans, text_passages
from pdf_evidence import chunks_for_pages, retrieve, split_statements
from web_evidence import TextExtractor, web_passages, retrieve_web_passages, missing_evidence_terms


class GeneralPassageTests(unittest.TestCase):
    def test_fallback_web_paragraph_keeps_containing_edition_heading(self):
        text = 'HARBOR 1964 World Games\nThe games were held in Harbor during October 1964.'
        paragraphs = [c for c in web_passages(text) if c.get('passage_kind') == 'web_paragraph'
                      and c['excerpt'].startswith('The games')]
        self.assertTrue(paragraphs)
        for c in paragraphs:
            self.assertEqual(c['source_heading'], 'HARBOR 1964 World Games')
            self.assertIn(c['excerpt'], text)
            self.assertEqual(text[c['heading_start']:c['heading_end']], c['source_heading'])

    def test_bullet_prefixed_sentences_split_without_losing_qualifiers(self):
        text = '\u2022A sensor measures pressure.\n\ufffdIt does not measure temperature.\n\u2022The display reports readings.'
        parts = [text[a:b] for a, b in sentence_spans(text)]
        self.assertEqual(parts, ['\u2022A sensor measures pressure.', '\ufffdIt does not measure temperature.', '\u2022The display reports readings.'])
        self.assertIn('does not', parts[1])

    def test_longer_context_window_keeps_literal_subject_and_list(self):
        text = ('River writes music. Most pieces are short. His compositions span several categories. '
                'Dance pieces include waltzes. Other genres include studies and ballads.')
        source = text + ' Readers discuss them frequently.'
        passages = text_passages(source)
        windows = [p for p in passages if p['passage_kind'] == 'sentence_window']
        self.assertTrue(any(p['excerpt'] == text for p in windows))
        for p in passages:
            self.assertEqual(source[p['source_start']:p['source_end']], p['excerpt'])
            self.assertLessEqual(len(p['excerpt'].split()), 180)

    def test_shortlist_reserves_complete_window_over_clipped_duplicates(self):
        claim = 'River compositions include studies.'
        chunks = [{'page': 1, 'excerpt': f'River compositions include studies plus filler {i}'} for i in range(4)]
        complete = {'page': 1, 'excerpt': 'River writes music. His compositions include studies.',
                    'passage_kind': 'sentence_window'}
        selected = retrieve(chunks + [complete], claim)
        self.assertTrue(any(p.get('passage_kind') == 'sentence_window' for p in selected))
        self.assertEqual(len(selected), 3)

    def test_repeated_running_title_retains_literal_subject_and_offsets(self):
        pages = [{'page': i, 'text': f'{i}\n2. Early career\nHis work was popular. Readers admired his books.\nLiterature Lecture Alex Morgan Lee'} for i in range(1, 4)]
        contexts = [p for p in chunks_for_pages(pages) if p.get('source_context')]
        self.assertTrue(contexts)
        for p in contexts:
            self.assertIn('Alex Morgan Lee', p['model_text'])
            for c in p['source_context']:
                original = pages[p['page'] - 1]['text']
                self.assertEqual(original[c['source_start']:c['source_end']], c['text'])
            self.assertIn(p['excerpt'], pages[p['page'] - 1]['text'])

    def test_running_title_is_never_borrowed_from_another_page(self):
        pages = [{'page': i, 'text': f'His work was popular.\nLiterature Lecture Alex Morgan Lee'} for i in range(1, 4)]
        pages.append({'page': 4, 'text': 'Other subject\nHer work was also popular.'})
        for p in chunks_for_pages(pages):
            if p['page'] == 4:
                self.assertNotIn('Alex Morgan Lee', p.get('model_text', p['excerpt']))
                self.assertNotIn('source_context', p)

    def test_copyright_footer_is_not_added_as_subject_context(self):
        pages = [{'page': i, 'text': f'Section {i}\nAn original source sentence.\nCopyright Example University'} for i in range(1, 4)]
        self.assertFalse(any(p.get('source_context') for p in chunks_for_pages(pages)))

    def test_late_sentence_retains_its_literal_named_section_heading(self):
        text = ('1. Alex Morgan Lee (1980-2020)\nLee wrote several books. '
                'Critics admired the works. Lee was considered a leading writer.\n'
                '2. Sam Green (1970-2021)\nGreen was a painter. Green was widely known.')
        late = [p for p in text_passages(text) if p['excerpt'] == 'Lee was considered a leading writer.']
        self.assertEqual(len(late), 1)
        self.assertEqual(late[0]['source_heading'], '1. Alex Morgan Lee (1980-2020)')
        self.assertIn('Alex Morgan Lee', late[0]['model_text'])
        self.assertNotIn('Sam Green', late[0]['model_text'])
        for p in text_passages(text):
            self.assertEqual(text[p['source_start']:p['source_end']], p['excerpt'])
            if 'source_heading' in p:
                self.assertEqual(text[p['heading_start']:p['heading_end']], p['source_heading'])

    def test_heading_coordinates_reference_original_pdf_page(self):
        pages = [{'page': i, 'text': f'9. Repeated Header\n1. Alex Morgan Lee\nLee wrote books. Critics admired his work. Lee was widely known.\n{i}'} for i in range(1, 4)]
        for p in chunks_for_pages(pages):
            if 'source_heading' in p:
                original = pages[p['page'] - 1]['text']
                self.assertEqual(original[p['heading_start']:p['heading_end']], p['source_heading'])

    def test_identical_sentences_under_different_headings_keep_both_contexts(self):
        text = ('1. Alex Morgan Lee\nLee wrote books. Critics read them. The works were widely admired.\n'
                '2. Sam Green\nGreen painted pictures. Critics viewed them. The works were widely admired.')
        matches = [p for p in text_passages(text) if p['excerpt'] == 'The works were widely admired.']
        self.assertEqual({p['source_heading'] for p in matches}, {'1. Alex Morgan Lee', '2. Sam Green'})

    def test_initials_abbreviations_and_decimal_numbers(self):
        text = ('Dr. Alex J. River works in the U.S. office. '
                'The value is 3.14 units. Prof. Sam K. Moon approved it.')
        parts = [text[a:b] for a, b in sentence_spans(text)]
        self.assertEqual(len(parts), 3)
        self.assertEqual(parts[0], 'Dr. Alex J. River works in the U.S. office.')
        self.assertIn('3.14', parts[1])
        self.assertTrue(parts[2].startswith('Prof. Sam K. Moon'))
        self.assertEqual(split_statements(text), parts)

    def test_plain_markdown_and_numbered_sections_preserve_scope(self):
        for heading in ('Project Alpha', '# Project Alpha', '2. Project Alpha'):
            text = (heading + '\nAlpha opened in 2019. It supports remote access.\n\n'
                    '# Project Beta\nBeta opened in 2021. It does not support remote access.')
            parts = text_passages(text)
            self.assertTrue(any('Alpha opened' in p['excerpt'] and 'It supports' in p['excerpt'] for p in parts))
            self.assertFalse(any('Alpha opened' in p['excerpt'] and 'Beta opened' in p['excerpt'] for p in parts))
            for p in parts:
                self.assertEqual(text[p['source_start']:p['source_end']], p['excerpt'])

    def test_long_unpunctuated_source_tail_remains_available(self):
        text = ' '.join('word' + str(i) for i in range(650))
        parts = text_passages(text)
        self.assertTrue(any('word649' in p['excerpt'] for p in parts))
        self.assertTrue(all(len(p['excerpt'].split()) <= 180 for p in parts))
        self.assertTrue(all(p['excerpt'] in text for p in parts))

    def test_pdf_neighbouring_sentences_retain_pronouns_and_negation(self):
        pages = [{'page': 7, 'text': 'Research Notes\nAlex tested the compound. It did not cure the disease.'},
                 {'page': 8, 'text': 'A different compound cured the disease in mice.'}]
        parts = chunks_for_pages(pages)
        self.assertTrue(any('Alex tested' in p['excerpt'] and 'did not cure' in p['excerpt'] for p in parts))
        self.assertTrue(all(p['excerpt'] in pages[p['page'] - 7]['text'] for p in parts))

    def test_pdf_offsets_reference_original_page_after_header_cleanup(self):
        pages = [{'page': i, 'text': f'9. Repeated Topic\nAlex opened a laboratory in 2018.\n{i}'} for i in range(1, 4)]
        for p in chunks_for_pages(pages):
            if 'source_start' in p:
                original = pages[p['page'] - 1]['text']
                self.assertEqual(original[p['source_start']:p['source_end']], p['excerpt'])

    def test_unnumbered_narrative_retrieval_keeps_late_fact(self):
        text = ('Project Overview\nAster Research builds laboratory instruments. '
                'Its staff develops robust analytical tools. ' * 8
                + 'Aster Research opened its Tokyo laboratory in 2018.')
        claim = 'Aster Research opened a laboratory in Tokyo in 2018.'
        ranked = retrieve(chunks_for_pages([{'page': 1, 'text': text}]), claim)
        self.assertTrue(any('Tokyo laboratory in 2018' in p['excerpt'] for p in ranked))

    def test_sibling_main_regions_are_not_silently_dropped(self):
        parser = TextExtractor()
        parser.feed('<nav>Ignore navigation</nav><main><h1>Staff</h1><p>Alex directs the lab.</p></main>'
                    '<main><h1>Events</h1><p>The laboratory opened on March 12, 2018.</p></main>')
        text = '\n'.join(parser.parts)
        self.assertIn('Alex directs', text)
        self.assertIn('March 12, 2018', text)
        self.assertNotIn('Ignore navigation', text)

    def test_nested_main_article_is_not_duplicated(self):
        parser = TextExtractor()
        parser.feed('<main><article><h1>Results</h1><p>The result was inconclusive.</p></article></main>')
        self.assertEqual('\n'.join(parser.parts).count('inconclusive'), 1)

    def test_sibling_articles_do_not_inherit_each_others_heading(self):
        parser = TextExtractor()
        parser.feed('<main><article><h1>Alex Lee</h1><p>Alex works as a teacher.</p></article>'
                    '<article><p>Sam works as a surgeon.</p></article></main>')
        for p in parser.block_passages:
            if 'Sam works' in p['excerpt']:
                self.assertNotIn('Alex Lee', p['excerpt'])

    def test_long_html_paragraph_has_sentence_spans_and_heading_provenance(self):
        parser = TextExtractor()
        parser.feed('<main><h1>Laboratory timeline</h1><p>' +
                    'This paragraph contains background material. ' * 50 +
                    'Alex J. River became director on March 12, 2018.</p></main>')
        rows = parser.block_passages
        event = [r for r in rows if 'became director on March 12, 2018' in r['excerpt']]
        self.assertTrue(event)
        self.assertTrue(all('Laboratory timeline' in r['source_spans'] for r in event))
        self.assertTrue(all(len(r['excerpt'].split()) <= 180 for r in rows))

    def test_event_date_is_not_replaced_by_repeated_profile_captions(self):
        text = ('Dr. Alex J. River became director on March 12, 2018. '
                'The former director retired the previous day.')
        chunks = [{'excerpt': 'Alex J. River, director, 2018-present.'} for _ in range(20)] + web_passages(text)
        ranked = retrieve_web_passages(chunks, 'Alex River became director on March 12, 2018.', '')
        self.assertIn('became director on March 12, 2018', ranked[0]['excerpt'])

    def test_record_identity_matching_is_not_limited_to_filmographies(self):
        row = {'excerpt': 'Product catalogue\nOrion Suite (2019, discontinued)',
               'source_spans': ['Product catalogue', 'Orion Suite (2019, discontinued)'],
               'passage_kind': 'web_list_item'}
        other = {'excerpt': 'Product catalogue\nOrion Suite Pro (2019, available)',
                 'source_spans': ['Product catalogue', 'Orion Suite Pro (2019, available)'],
                 'passage_kind': 'web_list_item'}
        ranked = retrieve_web_passages([other, row], 'Orion Suite was discontinued in 2019.', '')
        self.assertEqual(ranked[0]['excerpt'], row['excerpt'])
        self.assertNotIn(other, ranked)

    def test_missing_numeric_details_trigger_discovery_hints(self):
        gaps = missing_evidence_terms('Alex Lee became director on March 12, 2018.',
                                      [{'excerpt': 'Alex Lee is the director.'}])
        self.assertIn('2018', gaps)
        self.assertIn('12', gaps)
        self.assertNotIn('lee', gaps)


if __name__ == '__main__':
    unittest.main()
