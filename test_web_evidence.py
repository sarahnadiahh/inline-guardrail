import socket
import unittest
from unittest.mock import Mock, patch
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import BaseModel
from demo_routes import create_demo_router
from gemini_guardrail import generate_answer
from web_evidence import check_web_answer, public_url, TextExtractor


class Pair(BaseModel):
    context: str
    response: str


class WebTests(unittest.TestCase):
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
    def test_retired_web_endpoint_does_not_call_provider(self, generate, settings):
        app = FastAPI(); app.include_router(create_demo_router(Mock(), Pair, Mock()))
        result = TestClient(app).post('/v1/demo/web', json={'question': 'What is a NIC?'})
        self.assertEqual(result.status_code, 404)
        generate.assert_not_called()
        settings.assert_not_called()


if __name__ == '__main__': unittest.main()
