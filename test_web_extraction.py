import unittest
from unittest.mock import Mock, patch
from pydantic import BaseModel
from web_evidence import TextExtractor, decode_source, web_passages, normalize_number_terms, check_web_answer, retrieve_web_passages
from pdf_evidence import retrieve


def extract(html):
    parser = TextExtractor()
    parser.feed(html)
    return '\n'.join(parser.parts)


class Pair(BaseModel):
    context: str
    response: str


class WebExtractionTests(unittest.TestCase):
    def test_labelled_profile_keeps_alias_and_position_with_same_name(self):
        parser=TextExtractor();parser.feed('<article><h1>Group member profiles</h1><p><strong>AL</strong><br>'
            'Stage Name: AL<br>Birth Name: Alex Lee<br>Position(s): Leader, Vocalist<br>Birthday: June 1</p></article>')
        roles=[p for p in parser.labelled_passages if 'Position(s): Leader, Vocalist' in p['excerpt']]
        self.assertTrue(roles)
        self.assertIn('Stage Name: AL',roles[0]['excerpt'])
        self.assertIn('Birth Name: Alex Lee',roles[0]['excerpt'])
        self.assertIn('Group member profiles',roles[0]['excerpt'])

    def test_labelled_paragraphs_do_not_mix_two_people(self):
        parser=TextExtractor();parser.feed('<article><h1>Group members</h1>'
            '<p>AL<br>Stage Name: AL<br>Birth Name: Alex Lee<br>Position: Leader</p>'
            '<p>SK<br>Stage Name: SK<br>Birth Name: Sam Kim<br>Position: Vocalist</p></article>')
        for passage in parser.labelled_passages:
            if 'Stage Name: SK' in passage['excerpt']:
                self.assertNotIn('Position: Leader',passage['excerpt'])
                self.assertNotIn('Birth Name: Alex Lee',passage['excerpt'])

    def test_repeated_labels_in_ambiguous_block_not_assigned_to_first_name(self):
        parser=TextExtractor();parser.feed('<p>Stage Name: AL<br>Position: Leader<br>'
                                         'Stage Name: SK<br>Position: Vocalist</p>')
        self.assertEqual(parser.labelled_passages,[])

    def test_qualifiers_in_labelled_role_are_retained(self):
        parser=TextExtractor();parser.feed('<p>AL<br>Name: Alex Lee<br>Alias: AL<br>Position: Former leader</p>')
        self.assertTrue(any('Position: Former leader' in p['excerpt'] for p in parser.labelled_passages))

    def test_visible_person_name_and_job_stay_grouped_across_intervening_labels(self):
        parser=TextExtractor();parser.feed('<div itemscope itemtype="https://schema.org/Person">'
            '<h1 itemprop="name">Alex Lee</h1><h2>Contact</h2><strong>Position:</strong>'
            '<div itemprop="jobTitle">Director of Research</div></div>')
        self.assertEqual(parser.person_passages[0]['excerpt'],'Alex Lee\nDirector of Research')

    def test_person_records_do_not_mix_different_people_or_hidden_fields(self):
        parser=TextExtractor();parser.feed('<main><div itemscope itemtype="https://schema.org/Person">'
            '<span itemprop="name">Alex Lee</span><div itemscope itemtype="https://schema.org/Person">'
            '<span itemprop="name">Sam Kim</span><span itemprop="jobTitle">Director</span></div></div>'
            '<div hidden itemscope itemtype="https://schema.org/Person"><span itemprop="name">Hidden Person</span>'
            '<span itemprop="jobTitle">Minister</span></div></main>')
        self.assertEqual([p['excerpt'] for p in parser.person_passages],['Sam Kim\nDirector'])

    def test_profile_name_and_designation_are_not_glued_together(self):
        text=extract('<main><div><span class="profile-person-name">Alex Lee</span>'
                     '<span class="profile-person-designation">Director of Research</span></div></main>')
        self.assertEqual(text,'Alex Lee\nDirector of Research')

    def test_ordinary_inline_word_formatting_stays_intact(self):
        self.assertEqual(extract('<main><p><span>Open</span><span>AI</span> uses <strong>text</strong>.</p></main>'),
                         'OpenAI uses text.')

    def test_complete_table_context_preferred_over_isolated_number_and_name(self):
        chunks=[{'excerpt':'10\nAlex Lee','passage_kind':'web_paragraph'},
                {'excerpt':'Directors\nNo. | Name\n10 | Alex Lee','passage_kind':'web_table_row'}]
        candidates=retrieve_web_passages(chunks,'Alex Lee is the 10th director.','')
        self.assertEqual(candidates[0]['passage_kind'],'web_table_row')

    def test_table_context_keeps_real_headings_and_columns_without_inventing_prose(self):
        parser=TextExtractor()
        parser.feed('<main><h1>Directors</h1><table><tr><th>No.</th><th>Name</th><th>Appointed</th></tr>'
                    '<tr><td>10</td><td><div>Alex <a href="/lee">Lee</a></div></td><td>24 November 2022</td></tr></table></main>')
        row=parser.table_passages[0]
        self.assertEqual(row['excerpt'],'Directors\nNo. | Name | Appointed\n10 | Alex Lee | 24 November 2022')
        self.assertEqual(row['source_spans'],['Directors','No. | Name | Appointed','10 | Alex Lee | 24 November 2022'])
        self.assertNotIn('became',row['excerpt'])
        self.assertIn('10 Alex Lee 24 November 2022','\n'.join(parser.parts))

    def test_no_missing_table_values_are_filled_in(self):
        parser=TextExtractor();parser.feed('<main><h1>Directors</h1><table><tr><th>No.</th><th>Name</th></tr>'
                                         '<tr><td></td><td>Alex Lee</td></tr></table></main>')
        self.assertNotIn('10',parser.table_passages[0]['excerpt'])

    def test_site_header_is_removed_even_without_main_or_article(self):
        self.assertEqual(extract('<header>Site navigation</header><p>A factual paragraph.</p>'),'A factual paragraph.')

    def test_table_cells_preserve_number_name_boundaries_and_row_context(self):
        text=extract('<main><table><tr><th>Number</th><th>Name</th></tr>'
                     '<tr><td>10</td><td>Alex <a href="/lee">Lee</a></td></tr></table></main>')
        self.assertEqual(text,'Number Name\n10 Alex Lee')

    def test_specific_ordinal_passage_beats_generic_profile_name_matches(self):
        chunks=[{'excerpt':'Alex Lee is the director of the organization. Alex Lee profile biography.'} for _ in range(5)]
        chunks.append({'excerpt':'He was appointed the tenth director of the organization on November 24, 2022.'})
        candidates=retrieve_web_passages(chunks,'Alex Lee is the 10th director of the organization.','Who is the director?')
        self.assertIn('tenth',candidates[0]['excerpt'])

    def test_unrelated_number_does_not_crowd_out_subject_evidence(self):
        chunks=[{'excerpt':'A garden has 10 trees and many flowers.'},
                {'excerpt':'Alex Lee is the tenth director of the organization.'}]
        candidates=retrieve_web_passages(chunks,'Alex Lee is the 10th director of the organization.','')
        self.assertIn('Alex Lee',candidates[0]['excerpt'])

    def test_inline_links_stay_in_their_sentence(self):
        text = extract('<main><p>Alex <a href="/lee">Lee</a> became the <strong>tenth</strong> director on <time>November 24, 2022</time>.</p></main>')
        self.assertEqual(text, 'Alex Lee became the tenth director on November 24, 2022.')

    def test_main_content_excludes_repeated_titles_and_layout(self):
        text = extract('<head><title>Profile | Organization</title></head><header>Organization menu</header>'
                       '<nav>Home Profile Contact</nav><main><h1>Profile</h1><p>Alex Lee is the director.</p>'
                       '<aside>Unrelated headlines</aside></main><footer>Copyright 2026</footer>')
        self.assertEqual(text, 'Profile\nAlex Lee is the director.')

    def test_article_header_is_not_lost_with_site_header(self):
        text = extract('<header>Site navigation</header><article><header><h1>Appointment</h1>'
                       '<time>November 24, 2022</time></header><p>Alex Lee was appointed director.</p></article>')
        self.assertIn('Appointment', text)
        self.assertIn('November 24, 2022', text)
        self.assertIn('Alex Lee was appointed director.', text)
        self.assertNotIn('Site navigation', text)

    def test_hidden_and_executable_text_is_not_evidence(self):
        text = extract('<main><p>Visible fact.</p><div hidden>Hidden fact</div><p aria-hidden="true">Hidden duplicate</p>'
                       '<div style="display: none">Hidden menu</div><script type="application/ld+json">Invented claim</script>'
                       '<template>Template claim</template></main>')
        self.assertEqual(text, 'Visible fact.')

    def test_empty_main_does_not_hide_readable_article(self):
        self.assertEqual(extract('<main></main><article><p>A readable article sentence.</p></article>'),
                         'A readable article sentence.')

    def test_standard_article_body_class_without_main_is_supported(self):
        text = extract('<div>Unrelated layout</div><div class="entry-content"><p>The event took place in 2022.</p></div>')
        self.assertEqual(text, 'The event took place in 2022.')

    def test_optional_paragraph_end_tags_remain_separate(self):
        self.assertEqual(extract('<main><p>First paragraph.<p>Second paragraph.</main>'),
                         'First paragraph.\nSecond paragraph.')

    def test_metadata_is_not_turned_into_a_dated_event_or_missing_ordinal(self):
        text = extract('<head><meta property="article:modified_time" content="2026-12-11"></head>'
                       '<main><h1>Profile</h1><p>Alex Lee is the director.</p><p>Alex Lee was born in 1947.</p></main>')
        self.assertNotIn('2026', text)
        self.assertNotIn('10th', text)
        self.assertNotIn('tenth', text)
        self.assertIn('1947', text)

    def test_utf8_without_http_charset_does_not_become_mojibake(self):
        data='Prime Minister’s Office — Profile'.encode('utf-8')
        self.assertEqual(decode_source(data, 'text/html', 'ISO-8859-1'), 'Prime Minister’s Office — Profile')

    def test_declared_charset_is_honored(self):
        data=b'<meta charset="windows-1252"><p>Office\x92s profile</p>'
        self.assertIn('Office’s profile', decode_source(data, 'text/html'))

    def test_extreme_nesting_is_bounded(self):
        with self.assertRaises(ValueError):
            extract('<div>'*300 + 'Deep text' + '</div>'*300)

    def test_ordinals_match_in_search_index_only(self):
        self.assertEqual(normalize_number_terms('tenth director'), normalize_number_terms('10th director'))
        self.assertEqual(normalize_number_terms('twenty-first century'), normalize_number_terms('21st century'))
        self.assertEqual(normalize_number_terms('24th November 2022'), '24 November 2022')

    def test_paragraphs_and_neighbor_context_are_literal_spans(self):
        text='Profile\nAlex Lee is the director.\nHe became the tenth director on November 24, 2022.'
        chunks=web_passages(text)
        self.assertTrue(any(c.get('passage_kind')=='web_paragraph' and 'He became' in c['excerpt'] for c in chunks))
        self.assertTrue(all(c['excerpt'] in text for c in chunks))

    @patch('web_evidence.fetch_source')
    def test_ordinal_retrieval_keeps_original_words_for_verifier(self, fetch):
        text=('Profile\nAlex Lee is the director.\nAlex Lee works at the organization.\n'
              'Alex Lee became the tenth director on November 24, 2022.')
        fetch.return_value={'url':'https://example.org/profile','text':text}
        seen=[]
        def verify(pair):
            seen.append(pair)
            result=Mock();result.model_dump.return_value={'verdict':'PASS' if 'tenth' in pair.context else 'BLOCK','pass_probability':.8}
            return result
        result=check_web_answer({'answer':'Alex Lee is the 10th director.','sources':[{'url':'https://example.org/profile','title':'Profile'}]},
                                '',verify,Pair,Mock())
        self.assertEqual(result['verdict'],'PASS')
        self.assertTrue(any('tenth' in pair.context for pair in seen))
        self.assertTrue(all(pair.response=='Alex Lee is the 10th director.' for pair in seen))


if __name__=='__main__':
    unittest.main()
