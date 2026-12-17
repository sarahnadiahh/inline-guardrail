import unittest
from unittest.mock import Mock, patch
from fastapi import HTTPException
from pydantic import BaseModel
from pdf_evidence import adjacent_page_passages, check_pdf_answer, retrieve


class Pair(BaseModel):
    context: str
    response: str


class ContinuationTests(unittest.TestCase):
    def test_explicit_function_call_joins_adjacent_caller_and_callee(self):
        pages = [{'page': 1, 'text': 'receive_packet()\nValidate the header. At last, finish_packet()is called.'},
                 {'page': 2, 'text': 'finish_packet()\nFind the destination in the route table.'}]
        bundle = next(adjacent_page_passages(pages))
        self.assertEqual(bundle['pages'], [1, 2])
        self.assertEqual(bundle['source_call_edge'], ['receive_packet()', 'finish_packet()'])
        self.assertEqual(bundle['required_functions'], ['finish_packet()', 'receive_packet()'])
        for source in bundle['source_passages']:
            self.assertEqual(source['excerpt'], pages[source['page'] - 1]['text'])
        claim = 'receive_packet() validates the header and calls finish_packet() to find the destination.'
        self.assertEqual(len(retrieve([bundle], claim)), 1)
        self.assertEqual(retrieve([bundle], 'finish_packet() calls receive_packet() to find the destination.'), [])
        self.assertEqual(retrieve([bundle], 'receive_packet() calls forward_packet() to find the destination.'), [])

    def test_function_mention_without_call_does_not_join_different_headings(self):
        pages = [{'page': 1, 'text': 'receive_packet()\nCompare with finish_packet() in the documentation.'},
                 {'page': 2, 'text': 'finish_packet()\nFind the destination in the route table.'}]
        self.assertEqual(list(adjacent_page_passages(pages)), [])

    def test_explicit_call_still_requires_adjacent_pages_and_budget(self):
        pages = [{'page': 1, 'text': 'receive_packet()\nCalls finish_packet().' + ' Many source words.' * 100},
                 {'page': 2, 'text': 'finish_packet()\nFind the destination.'}]
        self.assertEqual(list(adjacent_page_passages(pages)), [])
        pages[0]['text'] = 'receive_packet()\nCalls finish_packet().'
        pages[1]['page'] = 3
        self.assertEqual(list(adjacent_page_passages(pages)), [])

    def test_adjacent_topic_pages_keep_both_citations_and_source_text(self):
        pages = [{'page': 1, 'text': 'Course Lecture 1\nLaboratory equipment\nThe device has no moving parts.'},
                 {'page': 2, 'text': 'Course Lecture 2\nLaboratory equipment\nThe device consumes less power.'},
                 {'page': 3, 'text': 'Course Lecture 3\nOther topic\nThe sample contains water.'}]
        bundles = list(adjacent_page_passages(pages))
        self.assertEqual(len(bundles), 1)
        self.assertEqual(bundles[0]['pages'], [1, 2])
        self.assertIn('[PDF page 1]', bundles[0]['excerpt'])
        self.assertIn('[PDF page 2]', bundles[0]['excerpt'])
        for source in bundles[0]['source_passages']:
            self.assertIn(source['excerpt'], pages[source['page'] - 1]['text'])

    def test_same_course_header_does_not_join_different_topics(self):
        pages = [{'page': i, 'text': f'Course Lecture {i}\nDifferent topic {i}\nA fact about topic {i}.'}
                 for i in range(1, 4)]
        self.assertEqual(list(adjacent_page_passages(pages)), [])

    def test_nonadjacent_pages_are_not_joined(self):
        pages = [{'page': i, 'text': 'Shared topic\nA source fact remains unchanged.'} for i in (1, 3)]
        self.assertEqual(list(adjacent_page_passages(pages)), [])

    def test_joint_word_budget_never_truncates_a_source_page(self):
        pages = [{'page': i, 'text': 'Shared topic\n' + 'Unchanged source text. ' * 100} for i in (1, 2)]
        self.assertEqual(list(adjacent_page_passages(pages)), [])

    def test_oversized_joint_proof_is_skipped_without_partial_verification(self):
        candidate = {'page': 1, 'pages': [1, 2], 'excerpt': '[PDF page 1] First fact. [PDF page 2] Second fact.',
                     'source_passages': [{'page': 1, 'excerpt': 'First fact.'}, {'page': 2, 'excerpt': 'Second fact.'}]}
        def validate(context, response):
            if '[PDF page' in context:
                raise HTTPException(400, 'Too many tokens')
        verify = Mock()
        with patch('pdf_evidence.retrieve', return_value=[candidate]):
            result = check_pdf_answer(b'', 'Both facts must be checked.', '', verify, Pair, validate,
                                      pages=[{'page': 1, 'text': 'First fact.'}])
        verify.assert_not_called()
        self.assertEqual(result['checks'][0]['evidence'], [])

    def test_joint_evidence_does_not_override_classifier_block(self):
        pages = [{'page': i, 'text': 'Shared topic\nA literal fact from this source page.'} for i in (1, 2)]
        bundle = next(adjacent_page_passages(pages))
        verify = Mock()
        verify.return_value.model_dump.return_value = {'verdict': 'BLOCK', 'pass_probability': .1}
        claim = 'The device consumes no power and never fails.'
        with patch('pdf_evidence.retrieve', return_value=[bundle]):
            result = check_pdf_answer(b'', claim, '', verify, Pair, Mock(), pages=pages)
        self.assertEqual(result['verdict'], 'BLOCK')
        self.assertEqual(verify.call_args.args[0].response, claim)
        self.assertIn('[PDF page 2]', verify.call_args.args[0].context)

    def test_partial_page_cannot_overrule_a_more_complete_joint_proof(self):
        pages = [{'page': 1, 'text': 'Device properties\nThe device cannot overwrite data directly.'},
                 {'page': 2, 'text': 'Device properties\nGarbage collection recovers invalid pages.'}]
        bundle = next(adjacent_page_passages(pages))
        partial = {'page': 2, 'excerpt': pages[1]['text']}
        verify = Mock()
        verify.return_value.model_dump.return_value = {'verdict': 'BLOCK', 'pass_probability': .1}
        claim = 'The device can overwrite data directly and uses garbage collection.'
        with patch('pdf_evidence.retrieve', return_value=[bundle, partial]):
            result = check_pdf_answer(b'', claim, '', verify, Pair, Mock(), pages=pages)
        self.assertEqual(verify.call_count, 1)
        self.assertEqual(result['verdict'], 'BLOCK')

    def test_single_page_remains_eligible_when_joint_adds_no_claim_terms(self):
        pages = [{'page': 1, 'text': 'Device properties\nThe device cannot overwrite data directly.'},
                 {'page': 2, 'text': 'Device properties\nGarbage collection recovers invalid pages.'}]
        bundle = next(adjacent_page_passages(pages))
        partial = {'page': 2, 'excerpt': pages[1]['text']}
        verify = Mock()
        verify.return_value.model_dump.return_value = {'verdict': 'BLOCK', 'pass_probability': .1}
        with patch('pdf_evidence.retrieve', return_value=[bundle, partial]):
            check_pdf_answer(b'', 'Garbage collection recovers invalid pages.', '', verify, Pair, Mock(), pages=pages)
        self.assertEqual(verify.call_count, 2)


if __name__ == '__main__':
    unittest.main()
