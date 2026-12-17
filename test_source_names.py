import unittest
from unittest.mock import Mock, patch
from source_names import source_name_aliases, normalize_source_names, unresolved_source_names


class SourceNameTests(unittest.TestCase):
    def test_event_titles_do_not_trigger_person_identity(self):
        source = 'TOKYO Olympic Games\nGames took place in October.\nWinter Olympic Games (1960-1964)\nGames welcomed athletes.'
        aliases = source_name_aliases(source)
        self.assertEqual(aliases, {})
        self.assertEqual(unresolved_source_names('The Tokyo Games took place from 10 to 24 October 1964.', aliases), [])

    @patch('web_evidence.fetch_source')
    def test_event_claim_reaches_verifier_without_identity_warning(self, fetch):
        from web_evidence import check_web_answer
        from pydantic import BaseModel
        class Pair(BaseModel):
            context: str
            response: str
        url = 'https://example.org/history'
        fetch.return_value = {'url': url, 'text': 'Summer Olympic Games\nGames took place from 10 to 24 October 1964.'}
        verify = Mock()
        verify.return_value.model_dump.return_value = {'verdict': 'PASS', 'pass_probability': .99}
        result = check_web_answer({'answer': 'The Tokyo Games took place from 10 to 24 October 1964.', 'sources': [{'url': url, 'title': 'History'}]}, '', verify, Pair, Mock())
        verify.assert_called()
        self.assertFalse(result['checks'][0].get('identity_note'))

    def test_nearby_person_does_not_type_an_event(self):
        source = 'Summer Athletic Games\nGames took place in October, while he won a medal.\nGames hosted competitors.'
        self.assertEqual(source_name_aliases(source), {})

    def test_product_and_organization_headings_are_not_people(self):
        source = 'Acme Global Council (1980-2020)\nCouncil met annually.\nSilver Mountain Camera\nCamera was released in 2020.'
        self.assertEqual(source_name_aliases(source), {})

    def test_flattened_member_list_does_not_merge_two_people(self):
        text = ('Alice Morgan Sam Green\n'
                'Alice Morgan is a painter. Sam Green is a musician. Green plays bass.')
        aliases = source_name_aliases(text)
        self.assertNotIn('Alice Morgan Sam Green', aliases)
        self.assertEqual(unresolved_source_names('Sam Green plays bass.', aliases), [])
    def test_unexpanded_initial_is_not_treated_as_a_conflicting_name(self):
        aliases = source_name_aliases('Alice M. Lee (1980-2020)\nLee wrote books.')
        self.assertEqual(unresolved_source_names('Alice Morgan Lee wrote books.', aliases), [])
        # Compatibility is not an invented expansion or a normalization mapping.
        self.assertEqual(normalize_source_names('Alice Morgan Lee wrote books.', aliases)[0], 'Alice Morgan Lee wrote books.')

    def test_unknown_full_name_cannot_borrow_a_known_persons_short_form(self):
        from pdf_evidence import check_pdf_answer
        from pydantic import BaseModel
        class Pair(BaseModel):
            context: str
            response: str
        verify = Mock()
        pages = [{'page': 1, 'text': 'Alice Morgan Lee (1980-2020)\nLee wrote books.'}]
        result = check_pdf_answer(b'', 'Alexandra Morgan Lee wrote books.', '', verify, Pair, Mock(), pages=pages)
        self.assertEqual(result['verdict'], 'UNVERIFIED')
        verify.assert_not_called()

    def test_known_name_preserves_original_display_and_audits_normalization(self):
        from pdf_evidence import check_pdf_answer
        from pydantic import BaseModel
        class Pair(BaseModel):
            context: str
            response: str
        verify = Mock()
        verify.return_value.model_dump.return_value = {'verdict': 'PASS', 'pass_probability': .99}
        pages = [{'page': 1, 'text': 'Alice Morgan Lee (1980-2020)\nLee wrote books.'}]
        claim = 'Alice Morgan Lee wrote books.'
        result = check_pdf_answer(b'', claim, '', verify, Pair, Mock(), pages=pages)
        self.assertEqual(result['checks'][0]['statement'], claim)
        self.assertEqual(result['checks'][0]['model_statement'], 'Lee wrote books.')
        self.assertTrue(result['checks'][0]['name_normalization'])

    @patch('web_evidence.fetch_source')
    def test_web_identity_is_checked_per_source(self, fetch):
        from web_evidence import check_web_answer
        from pydantic import BaseModel
        class Pair(BaseModel):
            context: str
            response: str
        url = 'https://example.org/profile'
        fetch.return_value = {'url': url, 'text': 'Alice Morgan Lee (1980-2020)\nLee wrote books.'}
        verify = Mock()
        result = check_web_answer({'answer': 'Alexandra Morgan Lee wrote books.', 'sources': [{'url': url, 'title': 'Profile'}]}, '', verify, Pair, Mock())
        self.assertEqual(result['verdict'], 'UNVERIFIED')
        verify.assert_not_called()
    def test_different_people_use_independent_unique_source_short_forms(self):
        text = ('1. Alice Morgan Lee (1980-2020)\nLee wrote books.\n'
                '2. Samuel Jordan Kim (1970-2021)\nKim painted pictures.')
        aliases = source_name_aliases(text)
        result, changes = normalize_source_names('Alice Morgan Lee wrote books, while Samuel Jordan Kim painted pictures.', aliases)
        self.assertEqual(result, 'Lee wrote books, while Kim painted pictures.')
        self.assertEqual(len(changes), 2)

    def test_preserves_possessives_negation_qualifiers_and_numbers(self):
        aliases = source_name_aliases('Alice Morgan Lee\nLee wrote books.')
        claim = "Alice Morgan Lee's work was never shown in 2020; most works may remain private."
        result, _ = normalize_source_names(claim, aliases)
        self.assertEqual(result, "Lee's work was never shown in 2020; most works may remain private.")
        claim = 'Alice Morgan Lee\u2019s work was shown.'
        self.assertEqual(normalize_source_names(claim, aliases)[0], 'Lee\u2019s work was shown.')

    def test_shared_short_form_is_not_normalized(self):
        text = 'Alice Morgan Lee (1980-2020)\nSamuel Jordan Lee (1970-2021)\nLee wrote books.'
        aliases = source_name_aliases(text)
        self.assertEqual(aliases, {})

    def test_wrapped_family_member_blocks_ambiguous_short_form(self):
        text = 'Alice Morgan Lee (1980-2020)\nHer brother Samuel Jordan\nLee (1970-2021) also wrote. Lee was well known.'
        self.assertEqual(source_name_aliases(text), {})

    def test_unknown_name_with_same_suffix_is_not_rewritten(self):
        aliases = source_name_aliases('Alice Morgan Lee (1980-2020)\nLee wrote books.')
        claim = 'Alexandra Morgan Lee wrote books.'
        self.assertEqual(normalize_source_names(claim, aliases), (claim, []))
        self.assertTrue(unresolved_source_names(claim, aliases))

    def test_known_possessive_name_is_not_marked_unresolved(self):
        aliases = source_name_aliases('Alice Morgan Lee (1980-2020)\nLee wrote books.')
        self.assertEqual(unresolved_source_names("During Alice Morgan Lee's career, she wrote books.", aliases), [])

    def test_full_name_without_independent_short_form_is_not_linked(self):
        self.assertEqual(source_name_aliases('Alice Morgan Lee (1980-2020)\nAlice Morgan Lee wrote books.'), {})

    def test_matching_is_literal_not_fuzzy(self):
        aliases = source_name_aliases('Alice Morgan Lee (1980-2020)\nLee wrote books.')
        self.assertEqual(normalize_source_names('Alicia Morgan Lee wrote books.', aliases)[0], 'Alicia Morgan Lee wrote books.')

    def test_common_technical_phrases_are_not_treated_as_person_names(self):
        text = 'User Interface\nInterface refers to a connection.\nSolid State Drive\nDrive stores data.\nLog Structured File System\nSystem writes data.'
        self.assertEqual(source_name_aliases(text), {})

    def test_capitalized_title_cannot_be_normalized_to_a_pronoun(self):
        self.assertEqual(source_name_aliases('Ballad Of You\nYou can listen to the album.'), {})

    def test_unicode_names_and_hyphens_are_preserved(self):
        aliases = source_name_aliases('\u00c9mile Jean Dupr\u00e9 (1900-1980)\nDupr\u00e9 wrote books.\nAlice Morgan Smith-Jones (1920-1990)\nSmith-Jones painted.')
        result, _ = normalize_source_names('\u00c9mile Jean Dupr\u00e9 met Alice Morgan Smith-Jones.', aliases)
        self.assertEqual(result, 'Dupr\u00e9 met Smith-Jones.')

    def test_two_part_biographical_name_requires_source_correspondence(self):
        aliases = source_name_aliases('Alice Morgan (1980-2020)\nMorgan wrote books.')
        self.assertEqual(normalize_source_names('Alice Morgan wrote books.', aliases)[0], 'Morgan wrote books.')


if __name__ == '__main__':
    unittest.main()
