"""Recompute saved scientific evidence. Run from project root: python -m scripts.audit."""
import hashlib
import json
import zipfile
import numpy as np
import pandas as pd
from evolvelab.data import ROOT,RAW,MANIFEST,PROCESSED,load_partitions
from evolvelab.domain import sequence,WT_KEY,POSITIONS
from evolvelab.experiment import run_trial,aggregate
from evolvelab.model import FitnessModel,metrics
from evolvelab.agent import METHODS

def main():
    out=ROOT/'outputs'
    artifact=json.loads((out/'experiment.json').read_text(encoding='utf-8'))
    recorded=json.loads((out/'metrics.json').read_text(encoding='utf-8'))
    manifest=json.loads(MANIFEST.read_text(encoding='utf-8'))
    checks=[]
    def check(name,ok,detail=''):
        checks.append({'check':name,'passed':bool(ok),'detail':detail})
        print(f'{"PASS" if ok else "FAIL"} {name} {detail}',flush=True)
        if not ok:raise AssertionError(name)
    check('source_sha256',hashlib.sha256(RAW.read_bytes()).hexdigest()==manifest['source_sha256'])
    parts=load_partitions()
    full=pd.read_csv(PROCESSED,keep_default_na=False)
    with zipfile.ZipFile(RAW) as z:
        raw=pd.read_csv(z.open('four_mutations_full_data.csv'),usecols=['Variants','Fitness','sequence'])
    source=raw.set_index('Variants').loc[full.key]
    check('all_variant_labels_match_source',np.allclose(full.fitness,source.Fitness,rtol=1e-12,atol=1e-12),f'n={len(full)}')
    check('all_sequences_match_source_first56',all(a==b[:56] for a,b in zip(full.sequence,source.sequence)))
    indices=[set(p.key) for p in parts.values()]
    check('partitions_mutually_disjoint',sum(map(len,indices))==len(set.union(*indices)))
    check('initial_manifest_matches',artifact['manifest']==manifest)
    models={name:FitnessModel(name,11).fit(parts['train']) for name in ('ridge','forest')}
    for name,model in models.items():
        for split in ('validation','test'):
            recomputed=metrics(parts[split],model.predict(parts[split].key)[0])
            target=recorded[split][name]
            check(f'{name}_{split}_metrics_recomputed',all(np.isclose(v,target[k],rtol=1e-9,atol=1e-10) for k,v in recomputed.items()))
    check('baseline_selected_on_validation',recorded['selected_on_validation']==max(recorded['validation'],key=lambda k:recorded['validation'][k]['spearman']))
    total_rows=0
    recomputed_trials=[]
    for seed in artifact['config']['seeds']:
        print(f'Recomputing 4 methods x 3 rounds for seed={seed}',flush=True)
        trials,traces=run_trial(parts,seed,artifact['config']['rounds'],artifact['config']['k'])
        expected=[t for t in artifact['trials'] if t['seed']==seed]
        for a,b in zip(trials,expected):
            check(f'{seed}_{a["method"]}_r{a["round"]}_selected_ids',
                  [r['key'] for r in a['recommendations']]==[r['key'] for r in b['recommendations']])
            for x,y in zip(a['recommendations'],b['recommendations']):
                for key in ('fitness','predicted_fitness','predicted_log1p','uncertainty_log','prediction_error','acquisition'):
                    if not np.isclose(x[key],y[key],rtol=1e-9,atol=1e-10):raise AssertionError((seed,a['method'],a['round'],x['key'],key))
                if x['sequence']!=y['sequence']:raise AssertionError('sequence drift')
                total_rows+=1
        recomputed_trials.extend(trials)
    recomputed=aggregate(recomputed_trials)
    check('all_summaries_recomputed',all(a.keys()==b.keys() and all(np.isclose(v,b[k],rtol=1e-9,atol=1e-10) if isinstance(v,(int,float)) else v==b[k] for k,v in a.items()) for a,b in zip(recomputed,artifact['summary'])))
    check('all_360_prediction_snapshots_recomputed',total_rows==360)
    check('no_claimed_llm_execution',artifact['config']['llm_executed'] is False)
    import pymupdf
    pdf=pymupdf.open(out/'pdf/experiment_report.pdf')
    check('report_5_pages',len(pdf)==5)
    text=''.join(page.get_text() for page in pdf)
    check('report_discloses_rule_mode','无真实 LLM 调用' in text and '失败' in text)
    result={'status':'passed','checks':checks,'n_recommendations_recomputed':total_rows,
            'not_verified':['Actual LLM provider calls','Independent initial data splits','Cloud/Docker build','Other-device LAN connection','GitHub publishing'],
            'evidence_scope':'Recomputed existing rules-only experiments; no new LLM or wet-lab experiments.'}
    (out/'audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(f'Audit passed: {len(checks)} checks; {total_rows} recommendation snapshots.',flush=True)

if __name__=='__main__':main()
