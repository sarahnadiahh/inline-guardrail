import base64
import io
import unittest
from unittest.mock import Mock, patch
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import BaseModel
from pypdf import PdfWriter
from pypdf.generic import DictionaryObject, NameObject, DecodedStreamObject
from demo_routes import create_demo_router
from pdf_evidence import extract_pages, chunks_for_pages, retrieve, split_statements, check_pdf_answer, normalize_slide_text, expand_list_claims, split_category_claim

INTERFACE_ANSWER = '''Based on the lecture slides, the types of interfaces covered are:
- Command Line Interface (CLI)
- Graphical User Interface (GUI)
- Natural User Interface (NUI)
- Tangible User Interface (TUI) and
Multimodal Interface'''


def sample_pdf():
    writer = PdfWriter()
    writer.add_blank_page(width=600, height=800)
    font = DictionaryObject({NameObject('/Type'): NameObject('/Font'), NameObject('/Subtype'): NameObject('/Type1'), NameObject('/BaseFont'): NameObject('/Helvetica')})
    for text in ['A device driver handles hardware interrupts.', 'The library closes at 8 PM.']:
        page = writer.add_blank_page(width=600, height=800)
        page[NameObject('/Resources')] = DictionaryObject({NameObject('/Font'): DictionaryObject({NameObject('/F1'): writer._add_object(font)})})
        stream = DecodedStreamObject()
        stream.set_data(f'BT /F1 14 Tf 30 700 Td ({text}) Tj ET'.encode())
        page[NameObject('/Contents')] = writer._add_object(stream)
    data = io.BytesIO(); writer.write(data)
    return data.getvalue()


class Pair(BaseModel):
    context: str
    response: str


class PDFTests(unittest.TestCase):
    def test_support_stops_further_inference_without_labelling_unchecked_passages(self):
        verify=Mock();verify.return_value.model_dump.return_value={'verdict':'PASS','pass_probability':.9,'latency_ms':1}
        candidates=[{'page':i,'excerpt':'The gate is open.','retrieval_score':4-i} for i in (1,2,3)]
        with patch('pdf_evidence.retrieve',return_value=candidates):
            result=check_pdf_answer(b'','The gate is open.','',verify,Pair,Mock(),pages=[{'page':1,'text':'The gate is open.'}])
        self.assertEqual(verify.call_count,1)
        check=result['checks'][0]
        self.assertEqual(check['checked_passages'],1)
        self.assertEqual(check['retrieved_passages'],3)
        self.assertTrue(check['stopped_after_support'])
        self.assertEqual(len(check['evidence']),1)

    def test_block_does_not_skip_later_supporting_passage(self):
        blocked=Mock();blocked.model_dump.return_value={'verdict':'BLOCK','pass_probability':.1,'latency_ms':1}
        supported=Mock();supported.model_dump.return_value={'verdict':'PASS','pass_probability':.9,'latency_ms':1}
        verify=Mock(side_effect=[blocked,supported])
        candidates=[{'page':i,'excerpt':'A relevant passage.','retrieval_score':3-i} for i in (1,2)]
        with patch('pdf_evidence.retrieve',return_value=candidates):
            result=check_pdf_answer(b'','A claim.','',verify,Pair,Mock(),pages=[{'page':1,'text':'Text.'}])
        self.assertEqual(result['verdict'],'PASS')
        self.assertEqual(verify.call_count,2)
    def test_narrative_sentence_candidates_preserve_literal_source(self):
        text = 'Composer Biography\nA named composer was born to a Russian father and a French mother. His mother died when he was fifteen years old. Further unrelated biographical details follow in this longer paragraph.'
        chunks = chunks_for_pages([{'page':1,'text':text}])
        focused = [c for c in chunks if c.get('passage_kind') in ('sentence', 'sentence_window')]
        self.assertTrue(any('A named composer was born' in c['excerpt'] for c in focused))
        self.assertTrue(all(c['excerpt'] in text and c['page']==1 for c in focused))
        self.assertFalse(any(c['excerpt'].startswith('His mother') for c in focused))
    def test_definition_passage_preserves_source_and_negation(self):
        text = 'Lecture title\n\u2022 Icons: Small pictures representing objects and actions.\n\u2022 Icons are not always text labels.\n10'
        chunks = chunks_for_pages([{'page': 10, 'text': text}])
        focused = [c for c in chunks if c.get('passage_kind') == 'definition_bullet']
        self.assertEqual(len(focused), 1)
        self.assertEqual(focused[0]['page'], 10)
        self.assertIn(focused[0]['excerpt'], text)
        self.assertEqual(focused[0]['excerpt'], 'Icons: Small pictures representing objects and actions.')

    def test_pronoun_definition_is_not_detached_from_subject(self):
        chunks = chunks_for_pages([{'page': 1, 'text': 'Touch interfaces\n\u2022 It: detects contact.'}])
        # A syntactic definition is allowed only with an explicit noun subject.
        self.assertFalse(any(c.get('passage_kind') == 'definition_bullet' for c in chunks))
    @patch('demo_routes.gemini_settings', side_effect=AssertionError('Local check must not access Gemini settings'))
    @patch('demo_routes.generate_answer', side_effect=AssertionError('Local check must not call Gemini'))
    def test_manual_pdf_works_without_key_or_generation_quota(self, generate, settings):
        verify=Mock();verify.return_value.model_dump.return_value={'verdict':'PASS','pass_probability':.9,'latency_ms':1}
        app=FastAPI();app.include_router(create_demo_router(verify,Pair,Mock()))
        response=TestClient(app).post('/v1/demo/pdf',json={'filename':'slides.pdf','pdf_base64':base64.b64encode(sample_pdf()).decode(),
            'answer':'A device driver handles hardware interrupts.'})
        self.assertEqual(response.status_code,200)
        self.assertEqual(response.json()['verdict'],'PASS')
        self.assertIsNone(response.json()['gemini_model'])
        generate.assert_not_called();settings.assert_not_called()

    def test_topic_retrieval_is_stable_across_coverage_wording(self):
        chunks = [{'page': 15, 'excerpt': 'Natural User Interface. It allows people to interact naturally. Touch, gesture and voice.'},
                  {'page': 18, 'excerpt': 'Eye-gaze interface can provide input in multimodal systems.'},
                  {'page': 3, 'excerpt': 'We will learn Command Line Interface, Natural User Interface, Multimodal Interface.'},
                  {'page': 23, 'excerpt': 'Multi-modal Interfaces combine multiple interaction methods.'}]
        for claim in ['The types of interfaces include Multimodal Interface.',
                      'The interfaces covered include Multimodal Interfaces.',
                      'The lecture covers Multimodal Interface.',
                      'One type of interface is the Multimodal Interface.',
                      'The provided slides discuss Multimodal Interfaces.']:
            found = retrieve(chunks, claim, 'What are the types of interfaces?')
            self.assertNotIn(15, [c['page'] for c in found])
            self.assertTrue(found[0]['direct_topic_match'])
            self.assertIn(found[0]['page'], (3, 23))
            self.assertTrue({3, 23}.issubset({c['page'] for c in found}))

    def test_missing_named_topic_does_not_retrieve_unrelated_generic_page(self):
        found = retrieve([{'page': 15, 'excerpt': 'Natural User Interface, Touch, Voice.'}],
                         'The types of interfaces include Multimodal Interface.')
        self.assertEqual(found, [])

    def test_direct_topic_page_beats_incidental_mentions(self):
        chunks = [{'page': page, 'excerpt': 'Eye-gaze interfaces provide combined input in multimodal systems. Interface examples and more interfaces.'} for page in (18, 11, 4, 21)]
        chunks.append({'page': 3, 'excerpt': 'We will learn\nMultimodal Interface\nRobots and drones'})
        ranked = retrieve(chunks, 'The interfaces covered include Multimodal Interfaces.')
        self.assertEqual(ranked[0]['page'], 3)
        self.assertTrue(ranked[0]['direct_topic_match'])
        self.assertFalse(ranked[1]['direct_topic_match'])

    def test_direct_match_never_overrides_classifier_block(self):
        verify = Mock(); verify.return_value.model_dump.return_value = {'verdict': 'BLOCK', 'pass_probability': .1}
        result = check_pdf_answer(b'', 'The interfaces covered include Multimodal Interfaces.', '', verify, Pair, Mock(),
                                  pages=[{'page': 3, 'text': 'Multimodal Interface'}])
        self.assertEqual(result['verdict'], 'BLOCK')
        self.assertTrue(result['checks'][0]['evidence'][0]['direct_topic_match'])

    def test_supported_direct_evidence_preferred_over_higher_probability_related_page(self):
        def verify(pair):
            result = Mock(); result.model_dump.return_value = {'verdict': 'PASS', 'pass_probability': .6 if 'Multimodal Interface' in pair.context else .95}
            return result
        result = check_pdf_answer(b'', 'The interfaces covered include Multimodal Interfaces.', '', verify, Pair, Mock(),
            pages=[{'page': 18, 'text': 'Eye-gaze interfaces provide input in multimodal systems.'},
                   {'page': 3, 'text': 'We will learn Multimodal Interface.'}])
        self.assertEqual(result['checks'][0]['evidence'][0]['page'], 3)

    @patch('pdf_evidence.expand_list_claims', side_effect=AssertionError('Prose parser must not run for structured claims'))
    def test_structured_claims_bypass_intro_and_list_parsing(self, parser):
        verify = Mock(); verify.return_value.model_dump.return_value = {'verdict': 'PASS', 'pass_probability': .9}
        result = check_pdf_answer(b'', '- A driver handles interrupts.', '', verify, Pair, Mock(),
                                  pages=[{'page': 2, 'text': 'A driver handles interrupts.'}],
                                  structured_claims=['A driver handles interrupts.'])
        self.assertEqual(len(result['checks']), 1)
        self.assertEqual(result['checks'][0]['statement'], 'A driver handles interrupts.')
        self.assertEqual(result['skipped_preambles'], [])

    def test_shared_category_subject_is_preserved(self):
        sentence = 'Based on the lecture slides, prototypes can be categorized into low-fidelity (lo-fi) and high-fidelity (hi-fi) prototypes.'
        claims = split_category_claim({'statement': sentence, 'model_statement': sentence})
        self.assertEqual(len(claims), 2)
        self.assertEqual(claims[0]['statement'], 'Low-fidelity prototypes are a type of prototype.')
        self.assertEqual(claims[1]['statement'], 'High-fidelity prototypes are a type of prototype.')
        self.assertTrue(all(c['original_statement'] == sentence for c in claims))

    def test_exclusive_counted_or_negated_categories_not_weakened(self):
        for sentence in ['Prototypes can only be categorized into low-fidelity and high-fidelity prototypes.',
                         'Prototypes can be categorized into exactly 2 types: low-fidelity and high-fidelity.',
                         'Prototypes cannot be categorized into low-fidelity and high-fidelity prototypes.']:
            claim = {'statement': sentence, 'model_statement': sentence}
            self.assertEqual(split_category_claim(claim), [claim])

    def test_each_category_requires_its_own_supporting_page(self):
        pages = [{'page': 10, 'text': 'Low-fidelity prototyping uses paper sketches.'},
                 {'page': 15, 'text': 'High-fidelity prototyping resembles the final product.'}]
        def verify(pair):
            expected = 'low' if pair.response.startswith('Low') else 'high'
            supported = expected in pair.context.lower()
            result = Mock(); result.model_dump.return_value = {'verdict': 'PASS' if supported else 'BLOCK', 'pass_probability': .9 if supported else .1}
            return result
        sentence = 'Prototypes can be categorized into low-fidelity and high-fidelity prototypes.'
        result = check_pdf_answer(b'', sentence, '', verify, Pair, Mock(), pages=pages)
        self.assertEqual(result['verdict'], 'PASS')
        self.assertEqual([c['evidence'][0]['page'] for c in result['checks']], [10, 15])
        missing = check_pdf_answer(b'', sentence, '', verify, Pair, Mock(), pages=pages[:1])
        self.assertEqual(missing['verdict'], 'BLOCK')
        self.assertEqual(missing['checks'][1]['evidence'], [])

    def test_list_intro_not_checked_and_all_five_items_preserved(self):
        claims, skipped = expand_list_claims(INTERFACE_ANSWER)
        self.assertEqual(len(claims), 5)
        self.assertEqual(len(skipped), 1)
        self.assertEqual(claims[-2]['model_statement'], 'We will learn Tangible User Interface.')
        self.assertEqual(claims[-1]['model_statement'], 'We will learn Multimodal Interface.')

    def test_substantive_negation_is_not_dropped_as_a_list_fragment(self):
        claims, skipped = expand_list_claims('The topics covered are:\n- Tangible User Interface is not covered and\nMultimodal Interface is absent.')
        joined = ' '.join(c['model_statement'] for c in claims)
        self.assertIn('not covered', joined)
        self.assertIn('is absent', joined)

    def test_arbitrary_intro_is_not_silently_omitted(self):
        claims, skipped = expand_list_claims('The deadline is tomorrow:\n- Submit the report.')
        self.assertEqual(skipped, [])
        self.assertEqual(len(claims), 2)

    def test_unknown_list_item_is_still_checked(self):
        claims, skipped = expand_list_claims('The topics covered are:\n- Olfactory User Interface (OUI)')
        self.assertEqual(claims[0]['model_statement'], 'We will learn Olfactory User Interface.')

    @patch('demo_routes.gemini_settings', return_value=('fake-key', 'gemini-test'))
    @patch('demo_routes.generate_answer', return_value={'status': 'answer', 'claims': ['A device driver handles hardware interrupts.'], 'answer': '- A device driver handles hardware interrupts.'})
    def test_pdf_question_generates_then_verifies_with_page_evidence(self, generate, settings):
        verify = Mock()
        verify.return_value.model_dump.return_value = {'verdict': 'PASS', 'pass_probability': .9, 'latency_ms': 1}
        app = FastAPI(); app.include_router(create_demo_router(verify, Pair, Mock()))
        encoded = base64.b64encode(sample_pdf()).decode()
        response = TestClient(app).post('/v1/demo/pdf', json={'filename': 'slides.pdf', 'pdf_base64': encoded,
            'question': 'What does a driver do?', 'model': 'gemini-selected'})
        self.assertEqual(response.status_code, 200)
        result = response.json()
        self.assertEqual(generate.call_args.kwargs['pdf_data'], encoded)
        self.assertEqual(generate.call_args.args[2], 'gemini-selected')
        self.assertEqual(result['checks'][0]['evidence'][0]['page'], 2)
        self.assertEqual(result['answer'], '- A device driver handles hardware interrupts.')
        self.assertEqual(result['structured_claims'], ['A device driver handles hardware interrupts.'])
        self.assertTrue(generate.call_args.kwargs['structured'])
        self.assertNotIn('fake-key', response.text)

    @patch('demo_routes.gemini_settings', return_value=('fake-key', 'gemini-test'))
    @patch('demo_routes.generate_answer', return_value={'status': 'abstain', 'claims': [], 'answer': 'INSUFFICIENT_INFORMATION'})
    def test_generated_pdf_abstention_is_not_pass_or_block(self, generate, settings):
        verify = Mock(); app = FastAPI(); app.include_router(create_demo_router(verify, Pair, Mock()))
        response = TestClient(app).post('/v1/demo/pdf', json={'filename': 'slides.pdf', 'pdf_base64': base64.b64encode(sample_pdf()).decode(), 'question': 'What is missing?'})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()['verdict'], 'ABSTAIN')
        verify.assert_not_called()

    @patch('demo_routes.generate_answer')
    def test_invalid_pdf_rejected_before_provider_call(self, generate):
        app = FastAPI(); app.include_router(create_demo_router(Mock(), Pair, Mock()))
        response = TestClient(app).post('/v1/demo/pdf', json={'filename': 'bad.pdf', 'pdf_base64': base64.b64encode(b'not pdf').decode(), 'question': 'Question?'})
        self.assertEqual(response.status_code, 400)
        generate.assert_not_called()

    def test_cleanup_preserves_negation_numbers_and_units(self):
        text = '\uf06c It does not cost\n25.50 dollars; x ≤ 10.\n• Some examples.'
        self.assertEqual(normalize_slide_text(text), 'It does not cost 25.50 dollars; x ≤ 10. Some examples.')

    @patch('pdf_evidence.extract_pages', return_value=[{'page': 15, 'text': 'High-Fidelity Prototyping\n\uf06c It looks like the final\nproduct.'}])
    def test_original_excerpt_is_preserved_but_clean_input_is_checked(self, extract):
        verify = Mock()
        verify.return_value.model_dump.return_value = {'verdict': 'PASS', 'pass_probability': .9, 'latency_ms': 1}
        result = check_pdf_answer(b'fixture', 'High-fidelity prototyping looks like the final product.', '', verify, Pair, Mock())
        evidence = result['checks'][0]['evidence'][0]
        self.assertIn('\uf06c', evidence['excerpt'])
        self.assertNotIn('\uf06c', verify.call_args.args[0].context)
        self.assertEqual(evidence['page'], 15)
        self.assertTrue(evidence['text_normalized'])

    def test_blank_pages_do_not_shift_citations(self):
        pages = extract_pages(sample_pdf())
        self.assertEqual(pages[0]['text'], '')
        candidates = retrieve(chunks_for_pages(pages), 'A driver handles hardware interrupts.')
        self.assertEqual(candidates[0]['page'], 2)
        self.assertIn(candidates[0]['excerpt'], pages[1]['text'])

    def test_invalid_pdf(self):
        with self.assertRaises(ValueError):
            extract_pages(b'not a PDF')

    def test_image_only_pdf_rejected(self):
        writer = PdfWriter(); writer.add_blank_page(width=100, height=100)
        buffer = io.BytesIO(); writer.write(buffer)
        with self.assertRaisesRegex(ValueError, 'No readable text'):
            extract_pages(buffer.getvalue())

    def test_every_sentence_is_checked(self):
        self.assertEqual(len(split_statements('A driver handles interrupts. The library closes at 8 PM.')), 2)
        with self.assertRaises(ValueError):
            split_statements('\n'.join(['Claim.'] * 13))

    def test_rejected_candidate_is_not_supporting_evidence(self):
        verify = Mock()
        verify.return_value.model_dump.return_value = {'verdict': 'BLOCK', 'pass_probability': .1, 'latency_ms': 1}
        result = check_pdf_answer(sample_pdf(), 'A device driver handles interrupts.', '', verify, Pair, Mock())
        self.assertEqual(result['verdict'], 'BLOCK')
        self.assertEqual(result['checks'][0]['evidence'][0]['page'], 2)
        self.assertEqual(result['unreadable_pages'], [1])

    def test_pdf_api_returns_page_and_original_excerpt(self):
        verify = Mock()
        verify.return_value.model_dump.return_value = {'verdict': 'PASS', 'pass_probability': .9, 'latency_ms': 1}
        app = FastAPI(); app.include_router(create_demo_router(verify, Pair, Mock()))
        response = TestClient(app).post('/v1/demo/pdf', json={'filename': 'slides.pdf', 'pdf_base64': base64.b64encode(sample_pdf()).decode(), 'answer': 'A device driver handles hardware interrupts.'})
        self.assertEqual(response.status_code, 200)
        evidence = response.json()['checks'][0]['evidence'][0]
        self.assertEqual(evidence['page'], 2)
        self.assertEqual(evidence['excerpt'], 'A device driver handles hardware interrupts.')


if __name__ == '__main__':
    unittest.main()
