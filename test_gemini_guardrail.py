import unittest
import tempfile
from pathlib import Path
from unittest.mock import Mock, patch

from gemini_guardrail import generate_answer, check_answer, read_local_settings, list_text_models, parse_claim_response, provider_error_details


class GeminiFlowTests(unittest.TestCase):
    def test_source_faithful_policy_applies_to_all_generation_modes(self):
        for mode in ({}, {'structured': True}, {'pdf_data': 'JVBERi0=', 'structured': True}, {'web': True}):
            with self.subTest(mode=mode):
                session = Mock()
                response = session.post.return_value
                response.ok = True; response.status_code = 200
                claim = 'Most devices may cache 4 pages but cannot overwrite them directly.'
                import json
                output = json.dumps({'status': 'answer', 'claims': [claim]}) if mode.get('structured') else claim
                response.json.return_value = {'candidates': [{'finishReason': 'STOP', 'content': {'parts': [{'text': output}]}}]}
                result = generate_answer(session, 'fake-key', 'gemini-test', claim, 'Describe the devices.', **mode)
                payload = session.post.call_args.kwargs['json']
                prompt = payload['contents'][0]['parts'][-1]['text']
                self.assertEqual(prompt.count('Answer wording requirements:'), 1)
                self.assertIn('quantifiers, negation and uncertainty unchanged', prompt)
                self.assertIn('Do not invent causal links or benefits', prompt)
                self.assertIn('one independently supported fact', prompt)
                self.assertEqual(result['claims'][0] if mode.get('structured') else
                                 result['answer'] if mode.get('web') else result, claim)
                self.assertEqual('tools' in payload, bool(mode.get('web')))

    def test_structured_reference_generation_has_no_search_tool(self):
        session=Mock();response=session.post.return_value
        response.ok=True;response.status_code=200
        response.json.return_value={'candidates':[{'finishReason':'STOP','content':{'parts':[
            {'text':'{"status":"answer","claims":["The gate is open."]}'}]}}]}
        result=generate_answer(session,'fake-key','gemini-test','The gate is open.','Describe the gate.',structured=True)
        payload=session.post.call_args.kwargs['json']
        self.assertNotIn('tools',payload)
        self.assertEqual(payload['generationConfig']['responseMimeType'],'application/json')
        self.assertIn('The gate is open.',payload['contents'][0]['parts'][0]['text'])
        self.assertEqual(result['claims'],['The gate is open.'])
    def test_search_quota_explains_separate_access_without_retry(self):
        session = Mock()
        response = session.post.return_value
        response.ok = False
        response.status_code = 429
        response.json.return_value = {'error': {'message': 'Quota exceeded'}}
        with self.assertRaisesRegex(RuntimeError, 'Search has separate tier and quota'):
            generate_answer(session, 'fake-key', 'model', '', 'Question?', web=True)
        self.assertEqual(session.post.call_count, 1)

    def test_structured_quota_details_are_redacted_and_malformed_entries_ignored(self):
        result = provider_error_details({'error': {'details': [
            {'@type': 'google.rpc.QuotaFailure', 'violations': None},
            {'@type': 'google.rpc.QuotaFailure', 'violations': [
                {'quotaMetric': 'search', 'description': 'secret-key', 'quotaDimensions': {'model': 'test'}}]},
            {'@type': 'google.rpc.RetryInfo', 'retryDelay': '60s'}]}}, 'secret-key', 'test', True)
        self.assertEqual(result['retry_delay'], '60s')
        self.assertEqual(result['quota_violations'][0]['quotaMetric'], 'search')
        self.assertNotIn('secret-key', str(result))

    def test_structured_output_contains_only_checked_facts(self):
        result = parse_claim_response('{"status":"answer","claims":["The lecture covers natural user interfaces.","Robots and drones are mentioned."]}')
        self.assertEqual(result['answer'], '- The lecture covers natural user interfaces.\n- Robots and drones are mentioned.')

    def test_malformed_or_inconsistent_claims_are_rejected(self):
        for text in ['not JSON', '{"status":"answer","claims":[]}',
                     '{"status":"abstain","claims":["A fact."]}',
                     '{"status":"answer","claims":["The topics covered are:"]}',
                     '{"status":"answer","claims":["A fact."],"answer":"Unchecked extra fact"}']:
            with self.assertRaises(RuntimeError): parse_claim_response(text)

    def test_structured_pdf_request_uses_schema_and_validates_response(self):
        session = Mock(); response = session.post.return_value
        response.ok = True; response.status_code = 200
        response.json.return_value = {'candidates': [{'finishReason': 'STOP', 'content': {'parts': [{'text': '{"status":"answer","claims":["A driver handles interrupts."]}'}]}}]}
        result = generate_answer(session, 'fake-key', 'gemini-test', '', 'Question?', pdf_data='JVBERi0=', structured=True)
        config = session.post.call_args.kwargs['json']['generationConfig']
        self.assertEqual(config['responseMimeType'], 'application/json')
        self.assertEqual(result['claims'], ['A driver handles interrupts.'])

    def test_pdf_sent_inline_without_google_search(self):
        session = Mock(); response = session.post.return_value
        response.ok = True; response.status_code = 200
        response.json.return_value = {'candidates': [{'finishReason': 'STOP', 'content': {'parts': [{'text': 'A driver handles interrupts.'}]}}]}
        answer = generate_answer(session, 'fake-key', 'gemini-test', '', 'What is a driver?', pdf_data='JVBERi0=')
        payload = session.post.call_args.kwargs['json']
        self.assertEqual(payload['contents'][0]['parts'][0]['inlineData'], {'mimeType': 'application/pdf', 'data': 'JVBERi0='})
        self.assertNotIn('tools', payload)
        self.assertEqual(answer, 'A driver handles interrupts.')

    def test_model_list_handles_pages_and_filters_non_text_models(self):
        first = Mock(ok=True)
        first.json.return_value = {"models": [
            {"name": "models/gemini-test-flash", "displayName": "Flash", "supportedGenerationMethods": ["generateContent"]},
            {"name": "models/gemini-test-image", "supportedGenerationMethods": ["generateContent"]},
            {"name": "models/gemini-embedding", "supportedGenerationMethods": ["embedContent"]},
        ], "nextPageToken": "next"}
        second = Mock(ok=True)
        second.json.return_value = {"models": [{"name": "models/gemini-test-pro", "supportedGenerationMethods": ["generateContent"]}]}
        session = Mock()
        session.get.side_effect = [first, second]
        result = list_text_models(session, "fake-key")
        self.assertEqual([item["id"] for item in result], ["gemini-test-flash", "gemini-test-pro"])
        self.assertEqual(session.get.call_args.kwargs["params"]["pageToken"], "next")

    @patch("gemini_guardrail.time.sleep")
    def test_generate_retries_and_ignores_thoughts(self, sleep):
        unavailable = Mock(status_code=503, ok=False)
        success = Mock(status_code=200, ok=True)
        success.json.return_value = {"candidates": [{"finishReason": "STOP", "content": {
            "parts": [{"thought": True, "text": "internal"}, {"text": "Closes at 8 PM."}]}}]}
        session = Mock()
        session.post.side_effect = [unavailable, success]
        self.assertEqual(generate_answer(session, "fake-key", "model", "reference", "question"), "Closes at 8 PM.")
        self.assertEqual(session.post.call_count, 2)
        self.assertTrue(session.post.call_args.args[0].endswith("models/model:generateContent"))

    def test_provider_message_redacts_key(self):
        session = Mock()
        response = session.post.return_value
        response.status_code = 400
        response.ok = False
        response.json.return_value = {"error": {"message": "Invalid credential private-test-key"}}
        with self.assertRaises(RuntimeError) as error:
            generate_answer(session, "private-test-key", "model", "reference", "question")
        self.assertNotIn("private-test-key", str(error.exception))
        self.assertIn("[REDACTED]", str(error.exception))

    def test_local_settings_handle_bom_quotes_and_equals(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / ".env"
            path.write_text('# local settings\nGEMINI_API_KEY="fake-key=123"\nGEMINI_MODEL=test-model\nOTHER=ignored\n', encoding="utf-8-sig")
            self.assertEqual(read_local_settings(path), {
                "GEMINI_API_KEY": "fake-key=123", "GEMINI_MODEL": "test-model"})

    def test_missing_settings_file(self):
        with tempfile.TemporaryDirectory() as folder:
            self.assertEqual(read_local_settings(Path(folder) / ".env"), {})

    def test_only_final_model_text_is_checked(self):
        session = Mock()
        session.post.return_value.ok = True
        session.post.return_value.json.return_value = {
            "status": "completed", "steps": [
                {"type": "thought", "content": [{"type": "text", "text": "internal"}]},
                {"type": "model_output", "content": [{"type": "text", "text": "Closes at 8 PM."}]},
            ],
        }
        self.assertEqual(generate_answer(session, "fake-key", "model", "reference", "question", api="interactions"),
                         "Closes at 8 PM.")

    def test_empty_answer_is_rejected(self):
        session = Mock()
        session.post.return_value.ok = True
        session.post.return_value.json.return_value = {"status": "completed", "steps": []}
        with self.assertRaises(RuntimeError):
            generate_answer(session, "fake-key", "model", "reference", "question")

    def test_quota_error_is_actionable_without_exposing_key(self):
        session = Mock()
        session.post.return_value.ok = False
        session.post.return_value.status_code = 429
        with self.assertRaises(RuntimeError) as error:
            generate_answer(session, "private-test-key", "model", "reference", "question")
        self.assertIn("HTTP 429", str(error.exception))
        self.assertIn("Quota", str(error.exception))
        self.assertNotIn("private-test-key", str(error.exception))

    def test_provider_failure_is_not_a_pass(self):
        session = Mock()
        session.post.return_value.ok = False
        session.post.return_value.status_code = 429
        with self.assertRaises(RuntimeError):
            generate_answer(session, "fake-key", "model", "reference", "question")

    def test_checks_answer_against_original_reference(self):
        session = Mock()
        session.post.return_value.json.return_value = {"verdict": "BLOCK"}
        result = check_answer(session, "http://127.0.0.1:8000", "original reference", "Gemini answer")
        self.assertEqual(result["verdict"], "BLOCK")
        self.assertEqual(session.post.call_args.kwargs["json"],
                         {"context": "original reference", "response": "Gemini answer"})


if __name__ == "__main__":
    unittest.main()
