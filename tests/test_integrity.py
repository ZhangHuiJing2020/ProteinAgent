"""Scientific invariants and API integration checks, not implementation mirrors."""
import json
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from evolvelab.data import load_partitions,VirtualOracle,MANIFEST,RAW,BLOB
from evolvelab.domain import WT,WT_KEY,POSITIONS,sequence,key_from_sequence,key_from_mutations
from evolvelab.model import FitnessModel
from evolvelab.agent import recommend
from evolvelab.api import app
from evolvelab.experiment import OUT,run_trial

class ScientificIntegrityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.parts=load_partitions()
        cls.model=FitnessModel('forest',11).fit(cls.parts['train'])

    def test_disjoint_and_unique_partitions(self):
        sets=[set(x.key) for x in self.parts.values()]
        self.assertEqual(sum(len(s) for s in sets),len(set.union(*sets)))
        for frame in self.parts.values():
            self.assertTrue(frame.key.is_unique)
            self.assertTrue(np.isfinite(frame.fitness).all())
        self.assertIn(WT_KEY,set(self.parts['train'].key))

    def test_source_hash_and_sequence_numbering(self):
        import hashlib,zipfile
        b=RAW.read_bytes()
        self.assertEqual(hashlib.sha1(f'blob {len(b)}\0'.encode()+b).hexdigest(),BLOB)
        self.assertEqual(''.join(WT[p-1] for p in POSITIONS),WT_KEY)
        with zipfile.ZipFile(RAW) as z:
            source=pd.read_csv(z.open(z.namelist()[0]),usecols=['Variants','sequence'])
        wt=source.loc[source.Variants==WT_KEY,'sequence'].iloc[0]
        self.assertEqual(WT,wt[:56])
        for key in ['WWLA','VDGV','LEGV']:
            self.assertEqual(key_from_sequence(sequence(key)),key)
        self.assertEqual(key_from_mutations('V39L:D40E'),'LEGV')
        with self.assertRaises(ValueError):
            key_from_mutations('V40L')
        with self.assertRaises(ValueError):
            key_from_sequence('A'+WT[1:])

    def test_oracle_reveals_once_and_rejects_outside_pool(self):
        oracle=VirtualOracle(self.parts['pool'])
        key=self.parts['pool'].key.iloc[0]
        self.assertEqual(oracle.measure([key]).key.tolist(),[key])
        with self.assertRaises(ValueError): oracle.measure([key])
        with self.assertRaises(ValueError): oracle.measure([WT_KEY])

    def test_hidden_pool_labels_cannot_affect_recommendation(self):
        p=self.parts
        catalogue=p['pool'].key.tolist()
        r1,t1=recommend(p['train'],catalogue,self.model,k=5)
        shuffled=p['pool'].copy()
        shuffled['fitness']=np.random.default_rng(99).permutation(shuffled.fitness)
        r2,t2=recommend(p['train'],shuffled.key.tolist(),self.model,k=5)
        self.assertEqual(r1,r2)
        self.assertEqual(t1,t2)
        self.assertFalse(set(x['key'] for x in r1)&set(p['train'].key))
        self.assertTrue(all(x['n_mutations']<=3 for x in r1))

    def test_saved_budget_and_prediction_snapshot(self):
        data=json.loads((OUT/'experiment.json').read_text(encoding='utf-8'))
        for seed in data['config']['seeds']:
            for method in ['random','model','rule_agent','knowledge_agent']:
                trials=[t for t in data['trials'] if t['seed']==seed and t['method']==method]
                self.assertEqual(len(trials),3)
                keys=[r['key'] for t in trials for r in t['recommendations']]
                self.assertEqual(len(keys),30)
                self.assertEqual(len(set(keys)),30)
                self.assertTrue(set(keys)<=set(self.parts['pool'].key))
                best=[t['best_so_far'] for t in trials]
                self.assertEqual(best,sorted(best))
                for t in trials:
                    self.assertEqual(t['n_observed'],768+t['round']*10)

    def test_full_loop_does_not_read_test_or_validation(self):
        minimal={name:self.parts[name] for name in ('train','pool')}
        r,_=run_trial(minimal,seed=11,rounds=1,k=2,methods=('knowledge_agent',))
        self.assertEqual(len(r[0]['recommendations']),2)

    def test_reproducible_and_llm_never_silently_falls_back(self):
        args=(self.parts['train'],self.parts['pool'].key.tolist(),self.model)
        a,_=recommend(*args,method='random',k=4,seed=123)
        b,_=recommend(*args,method='random',k=4,seed=123)
        self.assertEqual(a,b)
        with patch.dict('os.environ',{'LLM_ENABLED':'0'}):
            with self.assertRaises(ValueError):recommend(*args,k=3,use_llm=True)

    def test_llm_loop_contract_with_mock_provider_not_real_llm_evidence(self):
        def mock_plan(evidence,knowledge,max_mutations,options):
            return options[:20],{'mock':True}
        with patch('evolvelab.agent.llm_plan',side_effect=mock_plan):
            rows,traces=run_trial({s:self.parts[s] for s in ('train','pool')},rounds=2,k=2,
                                  methods=('knowledge_agent',),use_llm=True)
        self.assertEqual(len(rows),2)
        self.assertTrue(all(t['mode']=='llm' for t in traces))
        self.assertEqual(len({r['key'] for t in rows for r in t['recommendations']}),4)

class APIIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.client=TestClient(app)

    def test_frontend_and_artifacts(self):
        for path in ['/','/styles.css','/app.js','/api/health','/api/overview','/api/results','/api/traces']:
            self.assertEqual(self.client.get(path).status_code,200,path)

    def test_predict_validation_and_hidden_label_safety(self):
        r=self.client.post('/api/predict',json={'value':'VDGV'})
        self.assertEqual(r.status_code,200)
        self.assertEqual(r.json()['known_initial_fitness'],1.)
        self.assertEqual(self.client.post('/api/predict',json={'value':'XXXX'}).status_code,422)
        key=load_partitions()['pool'].key.iloc[0]
        r=self.client.post('/api/predict',json={'value':key}).json()
        self.assertIsNone(r['known_initial_fitness'])
        self.assertNotIn('fitness',r)

    def test_recommend_api_no_oracle_label(self):
        r=self.client.post('/api/recommend',json={'k':3})
        self.assertEqual(r.status_code,200,r.text)
        self.assertEqual(len(r.json()['recommendations']),3)
        self.assertNotIn('fitness',r.json()['recommendations'][0])
        self.assertEqual(self.client.post('/api/recommend',json={'k':0}).status_code,422)
        self.assertEqual(self.client.post('/api/recommend',json={'method':'bad'}).status_code,422)
        self.assertEqual(self.client.get('/api/download/missing').status_code,404)

if __name__=='__main__':unittest.main()
