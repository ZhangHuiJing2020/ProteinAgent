"""Shared-login and browser-origin behavior for network deployment."""
import os
import unittest
from unittest.mock import patch
from fastapi.testclient import TestClient
from evolvelab.api import app
from evolvelab.access import validate_access_config

class NetworkAccessTests(unittest.TestCase):
    def setUp(self):
        self.env = patch.dict(os.environ,{'EVOLVE_USERNAME':'researcher','EVOLVE_PASSWORD':'test-secret-only',
                                          'EVOLVE_REQUIRE_AUTH':'1'})
        self.env.start()
        self.addCleanup(self.env.stop)
        self.client = TestClient(app)
        self.auth = ('researcher','test-secret-only')

    def test_all_surfaces_require_login_except_health(self):
        self.assertEqual(self.client.get('/api/health').status_code,200)
        for path in ('/','/app.js','/docs','/api/overview','/api/results','/api/traces','/api/download/report.pdf'):
            response=self.client.get(path)
            self.assertEqual(response.status_code,401,path)
            self.assertIn('Basic',response.headers['www-authenticate'])
        self.assertEqual(self.client.post('/api/experiments',json={}).status_code,401)

    def test_credentials_and_malformed_headers(self):
        self.assertEqual(self.client.get('/',auth=self.auth).status_code,200)
        self.assertEqual(self.client.get('/api/overview',auth=self.auth).status_code,200)
        self.assertEqual(self.client.get('/',auth=('researcher','wrong')).status_code,401)
        for value in ('Basic ??','Bearer abc','Basic dGVzdA=='):
            self.assertEqual(self.client.get('/',headers={'Authorization':value}).status_code,401)

    def test_authenticated_cross_origin_writes_rejected(self):
        for headers in ({'Origin':'https://outside.example'},{'Sec-Fetch-Site':'cross-site'},{'Origin':'null'}):
            self.assertEqual(self.client.post('/api/predict',auth=self.auth,json={'value':'VDGV'},headers=headers).status_code,403)
        response=self.client.post('/api/predict',auth=self.auth,json={'value':'VDGV'},
                                  headers={'Origin':'http://testserver','Sec-Fetch-Site':'same-origin'})
        self.assertEqual(response.status_code,200)
        self.assertEqual(response.headers['cache-control'],'no-store')

    def test_required_password_fails_closed(self):
        with patch.dict(os.environ,{'EVOLVE_PASSWORD':''}):
            with self.assertRaises(ValueError):validate_access_config()
            self.assertEqual(self.client.get('/').status_code,503)

    def test_local_mode_without_password_remains_compatible(self):
        with patch.dict(os.environ,{'EVOLVE_PASSWORD':'','EVOLVE_REQUIRE_AUTH':'0'}):
            self.assertEqual(self.client.get('/').status_code,200)

if __name__=='__main__':unittest.main()
