"""Mock responses validate provider contracts only; these are not LLM experiments."""
import io
import json
import os
import unittest
from unittest.mock import patch
from evolvelab.agent import llm_plan

class LLMProviderSchemaTests(unittest.TestCase):
    def call_provider(self, content):
        wire={'choices':[{'message':{'content':json.dumps(content)}}]}
        response=io.BytesIO(json.dumps(wire).encode())
        with patch.dict(os.environ,{'LLM_ENABLED':'1','LLM_MODEL':'mock-model','LLM_API_KEY':'mock-only'}), \
             patch('evolvelab.agent.urllib.request.urlopen',return_value=response):
            return llm_plan({},False,3,['VDGV','ADGV'])

    def test_schema_and_alphabet_rejections(self):
        for invalid in ([],None,{'hypothesis':'test','keys':['VDG*']},
                        {'hypothesis':'test','keys':[]},{'hypothesis':1,'keys':['VDGV']}):
            with self.subTest(invalid=invalid):
                with self.assertRaises(ValueError):self.call_provider(invalid)

    def test_whitelist_and_valid_evidence_logging(self):
        with self.assertRaises(ValueError):
            self.call_provider({'hypothesis':'test','keys':['WWLA']})
        keys,audit=self.call_provider({'hypothesis':'mock evidence, not real LLM','keys':['VDGV','ADGV','VDGV']})
        self.assertEqual(keys,['VDGV','ADGV'])
        self.assertEqual(audit['provider_model'],'mock-model')
        self.assertNotIn('mock-only',json.dumps(audit))
