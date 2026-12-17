import socket
import requests
import unittest
from unittest.mock import Mock, patch
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import BaseModel
from demo_routes import create_demo_router
from gemini_guardrail import generate_answer
from web_evidence import check_web_answer, public_url, TextExtractor, select_claim_sources, _rank_web_passages, claim_ordered_table_context


class Pair(BaseModel):
    context: str
    response: str


class WebTests(unittest.TestCase):
    def test_table_order_uses_labels_not_matching_values(self):
        cells = [{'column_label': 'Rank', 'text': '1'},
                 {'column_label': 'President', 'text': 'Alex Morgan'},
                 {'column_label': 'Order of presidency', 'text': '3rd'},
                 {'column_label': 'Notes', 'text': 'Died in office'}]
        candidate = {'excerpt': 'Original row', 'source_spans': ['Presidents', 'Original row'], 'table_cells': cells}
        correct = claim_ordered_table_context(candidate, 'Alex Morgan was the third president.')
        incorrect = claim_ordered_table_context(candidate, 'Alex Morgan was the fourth president.')
        self.assertEqual(correct, incorrect)
        self.assertLess(correct.index('Order of presidency:'), correct.index('Rank:'))
        for cell in cells:
            self.assertIn(cell['column_label'] + ': ' + cell['text'], correct)
        self.assertEqual(candidate['excerpt'], 'Original row')
        self.assertEqual(candidate['table_cells'], cells)

    def test_shortlist_adds_missing_details_before_overlapping_topic_passages(self):
        claim = 'Harbor hosted the Games from 23 July to 8 August 2021 after postponement due to the pandemic.'
        chunks = [
            {'url': 'https://example.org/dates', 'excerpt': 'Harbor hosted the Games from 23 July to 8 August 2021.'},
            {'url': 'https://example.org/dates', 'excerpt': 'History: Harbor hosted the Games from 23 July to 8 August 2021.'},
            {'url': 'https://example.org/dates', 'excerpt': 'The Games in Harbor ran from 23 July to 8 August 2021.'},
            {'url': 'https://example.net/cause', 'excerpt': 'The Games underwent postponement due to the pandemic.'}]
        selected = _rank_web_passages(chunks, claim, '', limit=3)
        self.assertIn('https://example.net/cause', [c['url'] for c in selected])

    @patch('demo_routes.gemini_settings', return_value=('fake-key', 'gemini-test'))
    @patch('demo_routes.generate_answer')
    @patch('web_evidence.fetch_source')
    def test_missing_relation_in_selected_record_triggers_search_even_if_elsewhere_on_page(self, fetch, generate, settings):
        claim = 'Orion Record received a platinum certification.'
        listing, detail = 'https://example.org/list', 'https://example.net/detail'
        generate.side_effect = [
            {'answer': claim, 'sources': [{'url': listing, 'title': 'Catalogue'}]},
            {'answer': 'Ignore this replacement answer.', 'sources': [{'url': detail, 'title': 'Certification'}]}]
        pages = {
            listing: {'url': listing, 'text': 'Orion Record (2026)\nA different album received a platinum certification.',
                      'structured_passages': [{'excerpt': 'Catalogue\nOrion Record (2026)',
                       'passage_kind': 'web_list_item', 'source_spans': ['Catalogue', 'Orion Record (2026)']}]},
            detail: {'url': detail, 'text': 'Orion Record received a platinum certification.'}}
        fetch.side_effect = lambda url: pages[url]
        def verify(pair):
            supported = claim in pair.context
            result = Mock()
            result.model_dump.return_value = {'verdict': 'PASS' if supported else 'BLOCK', 'pass_probability': .99 if supported else .01}
            return result
        app = FastAPI(); app.include_router(create_demo_router(verify, Pair, Mock()))
        result = TestClient(app).post('/v1/demo/web', json={'question': 'Describe Orion Record.'}).json()
        self.assertEqual(generate.call_count, 2)
        self.assertEqual(result['answer'], claim)
        self.assertEqual(result['verdict'], 'PASS')
        self.assertIn('platinum', generate.call_args.args[4])

    @patch('demo_routes.gemini_settings', return_value=('fake-key', 'gemini-test'))
    @patch('demo_routes.generate_answer')
    @patch('web_evidence.fetch_source')
    def test_missing_number_in_relevant_listing_triggers_bounded_detail_search(self, fetch, generate, settings):
        claim = 'Orion Record is a 12-track record.'
        listing, detail = 'https://example.org/list', 'https://example.net/detail'
        generate.side_effect = [
            {'answer': claim, 'sources': [{'url': listing, 'title': 'Catalogue'}]},
            {'answer': 'This replacement prose must be ignored.', 'sources': [{'url': detail, 'title': 'Details'}]}]
        data = {
            listing: {'url': listing, 'text': 'Orion Record (2026)\nA different artist released 12 songs.',
                      'structured_passages': [{'excerpt': 'Catalogue\nOrion Record (2026)',
                       'passage_kind': 'web_list_item', 'source_spans': ['Catalogue', 'Orion Record (2026)']}]},
            detail: {'url': detail, 'text': 'Orion Record contains 12 tracks.'}}
        fetch.side_effect = lambda url: data[url]
        def verify(pair):
            supported = 'contains 12 tracks' in pair.context
            result = Mock()
            result.model_dump.return_value = {'verdict': 'PASS' if supported else 'BLOCK',
                                               'pass_probability': .99 if supported else .01}
            return result
        app = FastAPI(); app.include_router(create_demo_router(verify, Pair, Mock()))
        result = TestClient(app).post('/v1/demo/web', json={'question': 'Describe Orion Record.'}).json()
        self.assertEqual(generate.call_count, 2)
        self.assertEqual(result['fallback']['reason'], 'coverage_gaps')
        self.assertEqual(result['answer'], claim)
        self.assertEqual(result['verdict'], 'PASS')
        self.assertEqual(result['checks'][0]['evidence'][0]['url'], detail)

    @patch('web_evidence.fetch_source',return_value={'url':'https://example.org/a','text':'Alex Lee is the director of the institute.'})
    @patch('web_evidence.retrieve_web_passages')
    def test_supporting_passage_displayed_before_rejected_candidates(self, retrieve, fetch):
        retrieve.return_value=[{'excerpt':'An unrelated biography.','url':'https://example.org/a','retrieval_score':100},
                               {'excerpt':'Alex Lee is the director of the institute.','url':'https://example.org/a','retrieval_score':10}]
        rejected=Mock();rejected.model_dump.return_value={'verdict':'BLOCK','pass_probability':.01}
        supported=Mock();supported.model_dump.return_value={'verdict':'PASS','pass_probability':.98}
        verify=Mock(side_effect=[rejected,supported])
        result=check_web_answer({'answer':'Alex Lee is the director.','sources':[{'url':'https://example.org/a','title':'Guide'}]},'',verify,Pair,Mock())
        evidence=result['checks'][0]['evidence']
        self.assertEqual(result['verdict'],'PASS')
        self.assertEqual([e['verdict'] for e in evidence],['PASS','BLOCK'])
        self.assertEqual(evidence[0]['excerpt'],'Alex Lee is the director of the institute.')
        self.assertEqual(verify.call_count,2)

    @patch('demo_routes.gemini_settings',return_value=('fake-key','gemini-test'))
    @patch('demo_routes.generate_answer')
    @patch('web_evidence.fetch_source')
    def test_initial_budget_retains_different_claims_later_citation(self, fetch, generate, settings):
        answer='Alex Lee directs the institute. Alex Lee chairs the foundation.'
        sources=[{'url':f'https://example.org/institute-{i}','title':'Institute','grounded_segments':['Alex Lee directs the institute.']} for i in range(5)]
        sources.append({'url':'https://example.org/foundation','title':'Foundation','grounded_segments':['Alex Lee chairs the foundation.']})
        generate.return_value={'answer':answer,'sources':sources}
        fetch.side_effect=lambda url:{'url':url,'text':'Alex Lee chairs the foundation.' if url.endswith('foundation') else 'Alex Lee directs the institute.'}
        def verify(pair):
            supported=('foundation' in pair.response)==('foundation' in pair.context)
            result=Mock();result.model_dump.return_value={'verdict':'PASS' if supported else 'BLOCK','pass_probability':.9}
            return result
        app=FastAPI();app.include_router(create_demo_router(verify,Pair,Mock()))
        data=TestClient(app).post('/v1/demo/web',json={'question':'What does Alex Lee do?'}).json()
        self.assertEqual(data['verdict'],'PASS')
        self.assertEqual(generate.call_count,1)
        self.assertTrue(any(s['url'].endswith('foundation') for s in data['sources']))

    def test_source_selection_keeps_later_citation_for_uncovered_topic(self):
        sources=[{'url':f'https://example.org/biography-{i}','title':'Biography','grounded_segments':['Alex Lee directs the institute.']} for i in range(5)]
        foundation={'url':'https://example.org/leadership','title':'Leadership','grounded_segments':['Alex Lee chairs the foundation.']}
        sources.append(foundation)
        selected=select_claim_sources(sources,[{'terms':['foundation']}])
        self.assertEqual(selected[0],foundation)
        self.assertEqual(len(selected),4)
        self.assertEqual(len(sources),6)

    def test_citation_segment_is_not_fetched_evidence(self):
        verify=Mock()
        with patch('web_evidence.fetch_source',side_effect=ValueError('unreadable')):
            result=check_web_answer({'answer':'Alex Lee chairs the foundation.','sources':[{'url':'https://example.org/a','title':'Guide','grounded_segments':['Alex Lee chairs the foundation.']}]},'',verify,Pair,Mock())
        self.assertEqual(result['verdict'],'UNVERIFIED')
        verify.assert_not_called()

    @patch('web_evidence.fetch_source')
    def test_claim_citation_routes_to_relevant_source_without_forcing_pass(self, fetch):
        fetch.side_effect=lambda url:{'url':url,'text':'Alex Lee directs the institute.' if url.endswith('institute') else 'Alex Lee chairs the foundation.'}
        generated={'answer':'Alex Lee chairs the foundation.', 'sources':[
            {'url':'https://example.org/institute','title':'Institute','grounded_segments':['Alex Lee directs the institute.']},
            {'url':'https://example.org/foundation','title':'Foundation','grounded_segments':['Alex Lee chairs the foundation.']}]}
        verify=Mock();verify.return_value.model_dump.return_value={'verdict':'BLOCK','pass_probability':.1}
        result=check_web_answer(generated,'What does Alex Lee direct?',verify,Pair,Mock())
        self.assertEqual(verify.call_args_list[0].args[0].context,'Alex Lee chairs the foundation.')
        self.assertEqual(result['verdict'],'BLOCK')

    def test_provider_claim_associations_keep_original_chunk_indices(self):
        session=Mock();response=session.post.return_value
        response.ok=True;response.status_code=200
        response.json.return_value={'candidates':[{'finishReason':'STOP','content':{'parts':[{'text':'Alex Lee chairs the foundation.'}]},
            'groundingMetadata':{'groundingChunks':[{'image':{}},{'web':{'uri':'https://example.org/leadership','title':'Leadership'}}],
                                 'groundingSupports':[{'segment':{'text':'Alex Lee chairs the foundation.'},'groundingChunkIndices':[1]}]}}]}
        result=generate_answer(session,'fake-key','gemini-test','','Question?',web=True)
        self.assertEqual(result['sources'][0]['grounded_segments'],['Alex Lee chairs the foundation.'])

    @patch('demo_routes.gemini_settings',return_value=('fake-key','gemini-test'))
    @patch('demo_routes.generate_answer')
    @patch('web_evidence.fetch_source')
    def test_alternative_search_verifies_original_answer_not_alternative_prose(self, fetch, generate, settings):
        primary={'answer':'A NIC connects a computer to a network.',
                 'sources':[{'url':'https://blocked.example/nic','title':'blocked.example'}],
                 'search_html':'<div>Original search</div>','search_queries':['original query']}
        secondary={'answer':'This different answer must never be substituted.',
                   'sources':[{'url':'https://readable.example/nic','title':'Readable guide'}],
                   'search_html':'<div>Alternative search</div>','search_queries':['alternative query']}
        generate.side_effect=[primary,secondary]
        fetch.side_effect=[requests.exceptions.SSLError('TLS failed'),
                           {'url':'https://readable.example/nic','text':'A NIC connects a computer to a network.'}]
        verify=Mock();verify.return_value.model_dump.return_value={'verdict':'PASS','pass_probability':.9}
        app=FastAPI();app.include_router(create_demo_router(verify,Pair,Mock()))
        response=TestClient(app).post('/v1/demo/web',json={'question':'What is a NIC?'})
        self.assertEqual(response.status_code,200)
        data=response.json()
        self.assertEqual(data['verdict'],'PASS')
        self.assertEqual(data['answer'],primary['answer'])
        self.assertEqual(verify.call_args.args[0].response,primary['answer'])
        self.assertEqual(generate.call_count,2)
        self.assertIn('-site:blocked.example',generate.call_args.args[4])
        self.assertEqual(len(data['search_suggestions']),2)
        self.assertEqual(len(data['sources']),2)
        self.assertEqual(data['sources'][0]['status'],'unavailable')
        self.assertEqual(data['sources'][1]['status'],'retrieved')

    @patch('demo_routes.gemini_settings',return_value=('fake-key','gemini-test'))
    @patch('demo_routes.generate_answer')
    @patch('web_evidence.fetch_source',side_effect=ValueError('Not enough readable text.'))
    def test_alternative_search_is_bounded_and_failed_urls_are_not_refetched(self, fetch, generate, settings):
        generate.return_value={'answer':'A factual claim.','sources':[{'url':'https://blocked.example/a','title':'blocked.example'}]}
        verify=Mock();app=FastAPI();app.include_router(create_demo_router(verify,Pair,Mock()))
        response=TestClient(app).post('/v1/demo/web',json={'question':'Question?'})
        self.assertEqual(response.json()['verdict'],'UNVERIFIED')
        self.assertEqual(generate.call_count,2)
        self.assertEqual(fetch.call_count,1)
        verify.assert_not_called()

    @patch('demo_routes.gemini_settings',return_value=('fake-key','gemini-test'))
    @patch('demo_routes.generate_answer')
    @patch('web_evidence.fetch_source',side_effect=ValueError('unreadable'))
    def test_failed_alternative_preserves_unverified_original_result(self, fetch, generate, settings):
        generate.side_effect=[{'answer':'A factual claim.','sources':[{'url':'https://example.org/a','title':'Guide'}]},
                              RuntimeError('Search quota exceeded')]
        app=FastAPI();app.include_router(create_demo_router(Mock(),Pair,Mock()))
        response=TestClient(app).post('/v1/demo/web',json={'question':'Question?'})
        self.assertEqual(response.status_code,200)
        self.assertEqual(response.json()['verdict'],'UNVERIFIED')
        self.assertEqual(response.json()['answer'],'A factual claim.')

    @patch('demo_routes.gemini_settings',return_value=('fake-key','gemini-test'))
    @patch('demo_routes.generate_answer',return_value={'answer':'A NIC is a printer.','sources':[{'url':'https://example.org/a','title':'Guide'}]})
    @patch('web_evidence.fetch_source',return_value={'url':'https://example.org/a','text':'A NIC connects a computer to a network and is not a printer.'})
    def test_classifier_block_does_not_trigger_search_until_pass(self, fetch, generate, settings):
        verify=Mock();verify.return_value.model_dump.return_value={'verdict':'BLOCK','pass_probability':.1}
        app=FastAPI();app.include_router(create_demo_router(verify,Pair,Mock()))
        response=TestClient(app).post('/v1/demo/web',json={'question':'What is a NIC?'})
        self.assertEqual(response.json()['verdict'],'BLOCK')
        self.assertFalse(response.json()['fallback']['attempted'])
        self.assertEqual(generate.call_count,1)

    @patch('demo_routes.gemini_settings',return_value=('fake-key','gemini-test'))
    @patch('demo_routes.generate_answer')
    @patch('web_evidence.fetch_source')
    def test_missing_claim_topic_gets_one_search_and_retains_original_sources(self, fetch, generate, settings):
        first='Alex Lee directs the institute. Alex Lee also chairs the foundation.'
        generate.side_effect=[{'answer':first,'sources':[{'url':'https://example.org/institute','title':'Institute'}]},
                              {'answer':'Do not replace the original answer.','sources':[{'url':'https://example.org/foundation','title':'Foundation'}]}]
        def fetch_page(url):
            return {'url':url,'text':'Alex Lee directs the institute.' if url.endswith('institute') else 'Alex Lee chairs the foundation.'}
        fetch.side_effect=fetch_page
        def verify(pair):
            expected='foundation' if 'foundation' in pair.response else 'institute'
            result=Mock();result.model_dump.return_value={'verdict':'PASS' if expected in pair.context else 'BLOCK','pass_probability':.9}
            return result
        app=FastAPI();app.include_router(create_demo_router(verify,Pair,Mock()))
        response=TestClient(app).post('/v1/demo/web',json={'question':'What does Alex Lee direct?'})
        self.assertEqual(response.status_code,200)
        data=response.json()
        self.assertEqual(data['verdict'],'PASS')
        self.assertEqual(data['answer'],first)
        self.assertEqual(data['fallback']['reason'],'coverage_gaps')
        self.assertEqual(generate.call_count,2)
        self.assertEqual(fetch.call_count,2)
        self.assertIn('foundation',generate.call_args.args[4])
        self.assertEqual(len(data['sources']),2)

    @patch('demo_routes.gemini_settings',return_value=('fake-key','gemini-test'))
    @patch('demo_routes.generate_answer')
    @patch('web_evidence.fetch_source',return_value={'url':'https://example.org/a','text':'Alex Lee directs the institute.'})
    def test_missing_topic_discovery_is_not_driven_by_a_block_verdict(self, fetch, generate, settings):
        generate.return_value={'answer':'Alex Lee chairs the foundation.','sources':[{'url':'https://example.org/a','title':'Institute'}]}
        verify=Mock();verify.return_value.model_dump.return_value={'verdict':'PASS','pass_probability':.9}
        app=FastAPI();app.include_router(create_demo_router(verify,Pair,Mock()))
        data=TestClient(app).post('/v1/demo/web',json={'question':'Question?'}).json()
        self.assertEqual(data['fallback']['reason'],'coverage_gaps')
        self.assertEqual(generate.call_count,2)

    def test_search_tool_and_provider_citations(self):
        session = Mock(); response = session.post.return_value
        response.ok = True; response.status_code = 200
        response.json.return_value = {'candidates': [{'finishReason': 'STOP', 'content': {'parts': [{'text': 'A NIC connects a computer to a network.'}]}, 'groundingMetadata': {'groundingChunks': [{'web': {'uri': 'https://example.org/nic', 'title': 'NIC guide'}}], 'searchEntryPoint': {'renderedContent': '<div>Search</div>'}}}]}
        result = generate_answer(session, 'fake-key', 'gemini-test', '', 'What is a NIC?', web=True)
        self.assertEqual(session.post.call_args.kwargs['json']['tools'], [{'googleSearch': {}}])
        self.assertEqual(result['sources'][0]['url'], 'https://example.org/nic')
        self.assertNotIn('fake-key', str(result))

    def test_missing_sources_is_unverified_not_pass(self):
        verify = Mock()
        result = check_web_answer({'answer': 'A NIC connects to a network.', 'sources': []}, '', verify, Pair, Mock())
        self.assertEqual(result['verdict'], 'UNVERIFIED'); verify.assert_not_called()

    @patch('web_evidence.fetch_source', side_effect=ValueError('unreadable'))
    def test_failed_fetch_is_unverified(self, fetch):
        result = check_web_answer({'answer': 'A NIC connects to a network.', 'sources': [{'url': 'https://example.org/nic', 'title': 'Guide'}]}, '', Mock(), Pair, Mock())
        self.assertEqual(result['verdict'], 'UNVERIFIED')

    @patch('web_evidence.fetch_source', return_value={'url': 'https://example.org/nic', 'text': 'A NIC connects a computer to a network.'})
    def test_only_fetched_text_reaches_classifier(self, fetch):
        verify = Mock(); verify.return_value.model_dump.return_value = {'verdict': 'PASS', 'pass_probability': .9, 'latency_ms': 5}
        result = check_web_answer({'answer': 'A NIC connects a computer to a network.', 'sources': [{'url': 'https://example.org/nic', 'title': 'Guide'}]}, '', verify, Pair, Mock())
        self.assertEqual(result['verdict'], 'PASS')
        self.assertEqual(verify.call_args.args[0].context, 'A NIC connects a computer to a network.')
        self.assertEqual(result['checks'][0]['evidence'][0]['url'], 'https://example.org/nic')

    @patch('web_evidence.socket.getaddrinfo', return_value=[(socket.AF_INET, socket.SOCK_STREAM, 6, '', ('127.0.0.1', 80))])
    def test_private_sources_are_rejected(self, dns):
        with self.assertRaises(ValueError): public_url('http://localhost/secret')

    def test_scripts_do_not_become_evidence(self):
        parser = TextExtractor(); parser.feed('<p>Real text</p><script>fake claim</script>')
        self.assertEqual(parser.parts, ['Real text'])

    @patch('demo_routes.gemini_settings', return_value=('fake-key', 'gemini-test'))
    @patch('demo_routes.generate_answer', return_value={'answer': 'A NIC connects to a network.', 'sources': [], 'search_html': '', 'search_queries': []})
    def test_web_endpoint_searches_and_returns_unverified_without_sources(self, generate, settings):
        app = FastAPI(); app.include_router(create_demo_router(Mock(), Pair, Mock()))
        result = TestClient(app).post('/v1/demo/web', json={'question': 'What is a NIC?'})
        self.assertEqual(result.status_code, 200)
        self.assertEqual(result.json()['verdict'], 'UNVERIFIED')
        self.assertEqual(result.json()['source_kind'], 'web')
        self.assertTrue(generate.call_args.kwargs['web'])
        self.assertNotIn('fake-key', result.text)

    @patch('demo_routes.gemini_settings', return_value=('fake-key', 'gemini-test'))
    @patch('demo_routes.generate_answer', return_value={'answer': 'A NIC connects a computer to a network.', 'sources': [{'url':'https://example.org/nic','title':'NIC guide'}], 'search_html':'<div>Search suggestions</div>', 'search_queries':['NIC role']})
    @patch('web_evidence.fetch_source', return_value={'url':'https://example.org/nic','text':'A NIC connects a computer to a network.'})
    def test_web_route_returns_independently_checked_passages_and_search_suggestions(self, fetch, generate, settings):
        verify = Mock(); verify.return_value.model_dump.return_value = {'verdict':'PASS','pass_probability':.9,'latency_ms':1}
        app = FastAPI(); app.include_router(create_demo_router(verify, Pair, Mock()))
        response = TestClient(app).post('/v1/demo/web',json={'question':'What does a NIC do?','model':'gemini-chosen'})
        self.assertEqual(response.status_code,200)
        data=response.json()
        self.assertEqual(data['verdict'],'PASS')
        self.assertEqual(data['gemini_model'],'gemini-chosen')
        self.assertEqual(data['sources'][0]['status'],'retrieved')
        self.assertEqual(data['checks'][0]['evidence'][0]['url'],'https://example.org/nic')
        self.assertEqual(data['search_html'],'<div>Search suggestions</div>')
        self.assertEqual(verify.call_args.args[0].context,'A NIC connects a computer to a network.')

    @patch('demo_routes.generate_answer')
    def test_empty_question_never_spends_provider_quota(self, generate):
        app=FastAPI();app.include_router(create_demo_router(Mock(),Pair,Mock()))
        result=TestClient(app).post('/v1/demo/web',json={'question':'   '})
        self.assertEqual(result.status_code,400)
        generate.assert_not_called()

    @patch('demo_routes.gemini_settings',return_value=('fake-key','gemini-test'))
    @patch('demo_routes.generate_answer',side_effect=RuntimeError('Google Search quota exceeded'))
    def test_search_error_is_reported_instead_of_success(self, generate, settings):
        app=FastAPI();app.include_router(create_demo_router(Mock(),Pair,Mock()))
        result=TestClient(app).post('/v1/demo/web',json={'question':'Question?'})
        self.assertEqual(result.status_code,502)
        self.assertIn('quota',result.json()['detail'])

    @patch('demo_routes.gemini_settings',return_value=('fake-key','gemini-test'))
    @patch('demo_routes.generate_answer',return_value={'answer':'INSUFFICIENT_INFORMATION','sources':[]})
    def test_search_abstention_is_not_classified(self, generate, settings):
        verify=Mock();app=FastAPI();app.include_router(create_demo_router(verify,Pair,Mock()))
        result=TestClient(app).post('/v1/demo/web',json={'question':'Unknown?'})
        self.assertEqual(result.json()['verdict'],'ABSTAIN')
        verify.assert_not_called()

    @patch('web_evidence.fetch_source',return_value={'url':'https://example.org/nic','text':'A NIC connects a computer to a network.'})
    def test_draft_text_is_not_used_as_its_own_evidence(self, fetch):
        verify=Mock();verify.return_value.model_dump.return_value={'verdict':'BLOCK','pass_probability':.1}
        result=check_web_answer({'answer':'A NIC is a printer.','sources':[{'url':'https://example.org/nic','title':'Guide','text':'A NIC is a printer.'}]},'',verify,Pair,Mock())
        self.assertEqual(result['verdict'],'BLOCK')
        self.assertNotIn('printer',verify.call_args.args[0].context)

    @patch('web_evidence.fetch_source',return_value={'url':'https://example.org/nic','text':'A NIC connects a computer to a network.'})
    def test_citation_formatting_is_not_sent_as_factual_claim(self, fetch):
        verify=Mock();verify.return_value.model_dump.return_value={'verdict':'PASS','pass_probability':.9}
        check_web_answer({'answer':'A **NIC** connects a computer to a network [1].','sources':[{'url':'https://example.org/nic','title':'Guide'}]},'',verify,Pair,Mock())
        self.assertEqual(verify.call_args.args[0].response,'A NIC connects a computer to a network .')


if __name__ == '__main__': unittest.main()
