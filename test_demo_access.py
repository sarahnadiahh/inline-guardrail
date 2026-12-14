import unittest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from demo_access import DemoAccessMiddleware


class AccessTests(unittest.TestCase):
    def setUp(self):
        app=FastAPI()
        app.add_middleware(DemoAccessMiddleware,username='demo',password='test-password-only-123')
        @app.get('/')
        def home():return {'ok':True}
        @app.post('/v1/demo/text')
        def generate():return {'ok':True}
        self.client=TestClient(app)

    def test_all_routes_require_login(self):
        for path in ('/','/health','/docs','/openapi.json','/demo-assets/script.js'):
            r=self.client.get(path)
            self.assertEqual(r.status_code,401)
            self.assertIn('Basic',r.headers['www-authenticate'])
        self.assertEqual(self.client.post('/v1/demo/text').status_code,401)

    def test_valid_and_invalid_logins(self):
        self.assertEqual(self.client.get('/',auth=('demo','wrong')).status_code,401)
        r=self.client.get('/',auth=('demo','test-password-only-123'))
        self.assertEqual(r.status_code,200)
        self.assertEqual(r.headers['cache-control'],'no-store')

    def test_malformed_authorization_and_cross_site_are_rejected(self):
        for value in ('Basic !!!','Bearer token','Basic dXNlcg=='):
            self.assertEqual(self.client.get('/',headers={'Authorization':value}).status_code,401)
        r=self.client.post('/v1/demo/text',auth=('demo','test-password-only-123'),headers={'sec-fetch-site':'cross-site'})
        self.assertEqual(r.status_code,403)
        self.assertEqual(self.client.post('/v1/demo/text',auth=('demo','test-password-only-123'),headers={'sec-fetch-site':'same-origin'}).status_code,200)


if __name__=='__main__':unittest.main()
