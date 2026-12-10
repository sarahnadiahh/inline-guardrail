import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
import app
from test_api_nli_mapping import FakeSession, FakeTokenizer


class RestoredDemoRoutesTests(unittest.TestCase):
    def setUp(self):
        # Deliberately do not enter lifespan: use a fake verifier and no real key.
        self.client = TestClient(app.app)
        self.state = patch.dict(app.state, {
            'tokenizer':FakeTokenizer(), 'session':FakeSession([.05,.9,.05]),
            'valid_inputs':{'input_ids','attention_mask'}, 'dynamic_seq':True,
            'max_seq_len':512,
        }, clear=True)
        self.state.start()

    def tearDown(self):
        self.state.stop(); self.client.close()

    def test_models_route_uses_provider_without_returning_key(self):
        with patch('demo_routes.gemini_settings',return_value=('test-secret','test-model')), \
             patch('demo_routes.list_text_models',return_value=[{'id':'test-model','name':'Test'}]):
            response=self.client.get('/v1/demo/models')
        self.assertEqual(response.status_code,200)
        self.assertEqual(len(response.json()['models']),1)
        self.assertNotIn('test-secret',response.text)

    def test_manual_text_check_and_static_demo(self):
        self.assertEqual(self.client.get('/').status_code,200)
        self.assertEqual(self.client.get('/demo-assets/script.js').status_code,200)
        response=self.client.post('/v1/demo/text',json={
            'context':'The library closes at 8 PM.',
            'answer':'The library closes at 8 PM.', 'mode':'manual'})
        self.assertEqual(response.status_code,200,response.text)
        self.assertEqual(response.json()['verdict'],'PASS')

    def test_both_prediction_urls_and_health_work(self):
        for route in ['/predict','/v1/guardrail']:
            response=self.client.post(route,json={'context':'Source.','response':'Claim.'})
            self.assertEqual(response.status_code,200)
        self.assertTrue(self.client.get('/health').json()['model_loaded'])


if __name__=='__main__':
    unittest.main()
