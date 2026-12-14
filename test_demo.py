import unittest
from unittest.mock import Mock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import BaseModel

from demo_routes import create_demo_router


class Pair(BaseModel):
    context: str
    response: str


class DemoTests(unittest.TestCase):
    @patch('demo_routes.gemini_settings', return_value=('fake-key','gemini-test'))
    @patch('demo_routes.generate_answer', return_value={'answer':'- The library closes at 8 PM.\n- It is closed on Sundays.',
                                                      'claims':['The library closes at 8 PM.','It is closed on Sundays.']})
    def test_reference_generation_checks_each_structured_claim(self, generate, settings):
        response=self.client.post('/v1/demo/text',json={'context':'The library closes at 8 PM. It is closed on Sundays.',
                                                      'question':'What are the library hours?'})
        self.assertEqual(response.status_code,200)
        self.assertEqual(len(response.json()['checks']),2)
        self.assertTrue(generate.call_args.kwargs['structured'])
        self.assertNotIn('web',generate.call_args.kwargs)
        for check in response.json()['checks']:
            for evidence in check['evidence']:
                self.assertNotIn('page',evidence)
                self.assertEqual(evidence['title'],'Reference text')
        self.assertNotIn('fake-key',response.text)

    @patch('demo_routes.gemini_settings',side_effect=AssertionError('Local check needs no key'))
    def test_local_reference_works_without_gemini(self, settings):
        response=self.client.post('/v1/demo/text',json={'context':'The gate is open.','answer':'The gate is open.','mode':'manual'})
        self.assertEqual(response.status_code,200)
        self.assertIsNone(response.json()['gemini_model'])
        self.assertEqual(response.json()['source_kind'],'text')

    @patch('demo_routes.gemini_settings',return_value=('fake-key','gemini-test'))
    @patch('demo_routes.generate_answer',return_value={'answer':'INSUFFICIENT_INFORMATION','claims':[]})
    def test_reference_abstention_does_not_verify(self, generate, settings):
        response=self.client.post('/v1/demo/text',json={'context':'A source.','question':'Unknown?'})
        self.assertEqual(response.json()['verdict'],'ABSTAIN')
        self.verify.assert_not_called()

    def test_web_route_removed(self):
        self.assertEqual(self.client.post('/v1/demo/web',json={'question':'Anything?'}).status_code,404)

    @patch('demo_routes.gemini_settings',return_value=('fake-key','gemini-test'))
    @patch('demo_routes.generate_answer',return_value={'answer':'- The gate is open.\n- Entry costs 20 dollars.',
                                                      'claims':['The gate is open.','Entry costs 20 dollars.']})
    def test_one_unsupported_reference_claim_blocks_answer(self, generate, settings):
        supported=Mock();supported.model_dump.return_value={'verdict':'PASS','pass_probability':.9,'latency_ms':1}
        unsupported=Mock();unsupported.model_dump.return_value={'verdict':'BLOCK','pass_probability':.1,'latency_ms':1}
        self.verify.side_effect=[supported,unsupported]
        result=self.client.post('/v1/demo/text',json={'context':'The gate is open.','question':'Describe the gate and admission.'})
        self.assertEqual(result.status_code,200)
        self.assertEqual(result.json()['verdict'],'BLOCK')
        self.assertEqual([c['verdict'] for c in result.json()['checks']],['PASS','BLOCK'])

    @patch("demo_routes.read_local_settings", return_value={"GEMINI_API_KEY": "fake-key"})
    @patch("demo_routes.list_text_models", return_value=[{"id": "gemini-test", "name": "Test"}])
    def test_models_endpoint_never_returns_key(self, listed, settings):
        result = self.client.get("/v1/demo/models")
        self.assertEqual(result.status_code, 200)
        self.assertEqual(result.json()["models"][0]["id"], "gemini-test")
        self.assertNotIn("fake-key", result.text)

    @patch("demo_routes.read_local_settings", return_value={"GEMINI_API_KEY": "fake-key"})
    @patch("demo_routes.generate_answer", return_value="Claim")
    def test_selected_model_used_for_generation(self, generate, settings):
        result = self.client.post("/v1/demo", json={"context": "Source", "question": "Question?", "model": "gemini-test"})
        self.assertEqual(result.status_code, 200)
        self.assertEqual(generate.call_args.args[2], "gemini-test")
        self.assertEqual(result.json()["gemini_model"], "gemini-test")

    def test_invalid_model_name_rejected(self):
        result = self.client.post("/v1/demo", json={"context": "Source", "question": "Question?", "model": "../../invalid"})
        self.assertEqual(result.status_code, 422)

    def setUp(self):
        self.verify = Mock()
        self.verify.return_value.model_dump.return_value = {
            "verdict": "PASS", "latency_ms": 12.3, "model_mode": "nli-fast",
            "pass_probability": 0.9, "block_probability": 0.1, "confidence": 0.9,
        }
        self.validate = Mock()
        app = FastAPI()
        app.include_router(create_demo_router(self.verify, Pair, self.validate))
        self.client = TestClient(app)

    def test_homepage(self):
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn("Generate &amp; verify".replace("&amp;", "&"), response.text)

    def test_manual_does_not_call_gemini(self):
        with patch("demo_routes.generate_answer") as generate:
            result = self.client.post("/v1/demo", json={"mode": "manual", "context": "Source", "answer": "Claim"})
        self.assertEqual(result.status_code, 200)
        generate.assert_not_called()
        self.assertEqual(self.verify.call_args.args[0].context, "Source")

    def test_blocked_draft_available_for_demo_inspection(self):
        self.verify.return_value.model_dump.return_value["verdict"] = "BLOCK"
        result = self.client.post("/v1/demo", json={"mode": "manual", "context": "Source", "answer": "Bad claim"}).json()
        self.assertEqual(result["verdict"], "BLOCK")
        self.assertEqual(result["answer"], "Bad claim")

    @patch("demo_routes.read_local_settings", return_value={"GEMINI_API_KEY": "fake-key"})
    @patch("demo_routes.generate_answer", return_value="INSUFFICIENT_INFORMATION")
    def test_abstention_is_not_classified(self, generate, settings):
        result = self.client.post("/v1/demo", json={"context": "Source", "question": "Unknown?"})
        self.assertEqual(result.status_code, 200)
        self.assertEqual(result.json()["verdict"], "ABSTAIN")
        self.verify.assert_not_called()
        self.assertNotIn("fake-key", result.text)

    @patch("demo_routes.read_local_settings", return_value={"GEMINI_API_KEY": "fake-key"})
    @patch("demo_routes.generate_answer", side_effect=RuntimeError("Gemini temporarily unavailable"))
    def test_provider_error_is_not_pass(self, generate, settings):
        result = self.client.post("/v1/demo", json={"context": "Source", "question": "Question?"})
        self.assertEqual(result.status_code, 502)
        self.verify.assert_not_called()

    def test_blank_input_rejected(self):
        result = self.client.post("/v1/demo", json={"mode": "manual", "context": "  ", "answer": "Claim"})
        self.assertEqual(result.status_code, 400)
        self.verify.assert_not_called()


if __name__ == "__main__":
    unittest.main()
