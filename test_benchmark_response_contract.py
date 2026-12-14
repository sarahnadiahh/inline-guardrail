import asyncio
import unittest
from unittest.mock import patch

import httpx
import benchmark


class BenchmarkResponseContractTests(unittest.TestCase):
    def run_mock(self, handler):
        real_client=httpx.AsyncClient
        def factory(**kwargs):
            return real_client(transport=httpx.MockTransport(handler),**kwargs)
        with patch('benchmark.httpx.AsyncClient',side_effect=factory):
            return asyncio.run(benchmark.run_load_test(1,2))

    def test_reads_actual_api_token_count(self):
        result=self.run_mock(lambda request:httpx.Response(200,json={
            'token_count':285,'latency_ms':20,'verdict':'PASS'}))
        self.assertEqual(result['success'],2)
        self.assertEqual(result['avg_tokens'],285)
        self.assertEqual(result['min_tokens'],285)
        self.assertEqual(len(result['observations']),2)

    def test_warmup_failure_stops_measurement(self):
        with self.assertRaises(httpx.HTTPStatusError):
            self.run_mock(lambda request:httpx.Response(404,json={'detail':'Missing'}))

    def test_missing_response_fields_are_not_counted_as_successes(self):
        result=self.run_mock(lambda request:httpx.Response(200,json={'latency_ms':20}))
        self.assertEqual(result['success'],0)
        self.assertEqual(result['errors'],2)


if __name__=='__main__':
    unittest.main()
