import unittest
from unittest.mock import Mock, patch
from pydantic import BaseModel
from web_evidence import TextExtractor, decode_source, web_passages, normalize_number_terms, check_web_answer, retrieve_web_passages, prepare_web_claims
from pdf_evidence import retrieve


def extract(html):
    parser = TextExtractor()
    parser.feed(html)
    return '\n'.join(parser.parts)


class Pair(BaseModel):
    context: str
    response: str


class WebExtractionTests(unittest.TestCase):
    def test_listing_does_not_suppress_detail_from_an_independent_source(self):
        listing = {'url': 'https://example.org/list', 'excerpt': 'Album catalogue\nOrion Record (2026)',
                   'passage_kind': 'web_list_item', 'source_spans': ['Album catalogue', 'Orion Record (2026)']}
        detail = {'url': 'https://example.net/detail', 'excerpt': 'Orion Record contains 12 tracks.'}
        selected = retrieve_web_passages([listing, detail], 'Orion Record is a 12-track record.', '')
        self.assertTrue(any(c['url'] == detail['url'] for c in selected))
        self.assertIn('12 tracks', selected[0]['excerpt'])

    @patch('web_evidence.fetch_source')
    def test_unrelated_number_elsewhere_does_not_satisfy_claim_detail(self, fetch):
        url = 'https://example.org/list'
        fetch.return_value = {'url': url, 'text': 'Orion Record (2026)\nA different performer released 12 songs.',
            'structured_passages': [{'excerpt': 'Album catalogue\nOrion Record (2026)',
                'passage_kind': 'web_list_item', 'source_spans': ['Album catalogue', 'Orion Record (2026)']}]}
        verify = Mock()
        verify.return_value.model_dump.return_value = {'verdict': 'BLOCK', 'pass_probability': .01}
        result = check_web_answer({'answer': 'Orion Record is a 12-track record.',
                                  'sources': [{'url': url, 'title': 'Catalogue'}]}, '', verify, Pair, Mock())
        self.assertIn('12', result['coverage_gaps'][0]['terms'])

    def test_source_title_punctuation_and_dated_appearances(self):
        answer = ('Pond Naravit appeared in guest or supporting television roles in '
                  'The Gifted: Graduation (2020), Oops! Mr. Superstar Hit on Me (2022), '
                  'Dirty Laundry (2023), and Loneliness Society (2023). '
                  'Pond Naravit starred in main television roles in Fish upon the Sky (2021) '
                  'and Me and Thee (2025).')
        chunks = [{'excerpt': 'Oops! Mr. Superstar Hit on Me (2022, Unnamed Actor, Guest Role, Ep. 12)'}]
        claims = prepare_web_claims(answer, chunks)
        self.assertEqual(len(claims), 6)
        self.assertEqual(claims[1]['statement'], 'Pond Naravit appeared in guest or supporting television roles in Oops! Mr. Superstar Hit on Me (2022).')
        self.assertIn('Me and Thee (2025)', claims[-1]['statement'])
        self.assertTrue(all(c['original_statement'] for c in claims))
        self.assertFalse(any(c['statement'] == 'Mr.' for c in claims))

    def test_do_not_distribute_negation_counts_exclusivity_or_alternatives(self):
        for answer in ['Alex never starred in Alpha (2020) and Beta (2021).',
                       'Alex starred in only Alpha (2020) and Beta (2021).',
                       'Alex starred in exactly two works: Alpha (2020) and Beta (2021).',
                       'Alex starred in Alpha (2020) or Beta (2021).']:
            self.assertEqual(len(prepare_web_claims(answer, [])), 1, answer)

    def test_normal_sentence_boundaries_and_web_budget(self):
        claims = prepare_web_claims('Dr. Alex Lee directs the group. Alex Lee was born in 1990.', [])
        self.assertEqual(len(claims), 2)
        self.assertTrue(claims[0]['statement'].startswith('Dr. Alex'))
        with self.assertRaises(ValueError):
            prepare_web_claims('\n'.join('Alex is a director.' for _ in range(25)), [])

    def test_literal_list_heading_context_does_not_merge_people(self):
        parser = TextExtractor()
        parser.feed('<article><h1>Alex Biography</h1><h2>Filmography</h2><h3>TV Series</h3>'
                    '<ul><li>Alpha (2020, Guest Role)</li><li>Beta (2021, Main Role)</li></ul>'
                    '<h1>Sam Biography</h1><h2>Filmography</h2><ul><li>Gamma (2022)</li></ul></article>')
        rows = parser.list_passages
        self.assertEqual(rows[0]['source_spans'], ['Alex Biography', 'Filmography', 'TV Series', 'Alpha (2020, Guest Role)'])
        self.assertNotIn('Alex Biography', rows[-1]['excerpt'])
        self.assertNotIn('Beta', rows[0]['excerpt'])

    def test_exact_series_entry_precedes_specials_even_for_wrong_year_claim(self):
        row = {'excerpt': 'Alex Biography\nFilmography\nLoneliness Society (2023, Support Role)',
               'source_spans': ['Alex Biography', 'Filmography', 'Loneliness Society (2023, Support Role)'],
               'passage_kind': 'web_list_item'}
        chunks = [{'excerpt': 'Alex starred in Loneliness Society Special (2023, Main Role).'} for _ in range(15)] + [row]
        for year in (2023, 2099):
            claim = f'Alex appeared in supporting television roles in Loneliness Society ({year}).'
            self.assertEqual(retrieve_web_passages(chunks, claim, '')[0]['excerpt'], row['excerpt'])
            self.assertEqual(len(retrieve_web_passages(chunks, claim, '')), 1)

    def test_member_role_paragraph_is_not_crowded_out_by_captions(self):
        caption = 'Silica Gel in 2022 From left to right: Geon-jay, Chunchu, Han-joo, Choi Woong-hee'
        role = ('Silica Gel is a South Korean band. The band comprises Kim Han-joo '
                '(vocalist), Kim Geon-jay (drummer), and Choi Woong-hee (bassist).')
        chunks = [{'excerpt': caption + ' ' + str(i)} for i in range(15)]
        chunks.append({'excerpt': role})
        selected = retrieve_web_passages(chunks, 'Choi Woong-hee is the bassist for Silica Gel.', '')
        self.assertEqual(selected[0]['excerpt'], role)
        self.assertLessEqual(len(selected), 3)

    def test_relation_ranking_does_not_exclude_negated_evidence(self):
        negative = 'Alex Lee is not the bassist for Example Band.'
        chunks = [{'excerpt': 'Example Band photo: Alex Lee and other members.'} for _ in range(15)]
        chunks.append({'excerpt': negative})
        selected = retrieve_web_passages(chunks, 'Alex Lee is the bassist for Example Band.', '')
        self.assertEqual(selected[0]['excerpt'], negative)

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
