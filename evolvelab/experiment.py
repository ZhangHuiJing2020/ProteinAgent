"""Label-budget matched retrospective active learning and independent test evaluation."""
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from .data import ROOT, MANIFEST, load_partitions, VirtualOracle
from .model import FitnessModel, metrics
from .agent import METHODS, LABELS, recommend
from .domain import POSITIONS, WT_KEY, AA, GROUPS

OUT = ROOT/'outputs'

def train_baselines():
    parts = load_partitions()
    OUT.mkdir(exist_ok=True)
    models, validation = {},{}
    for kind in ('ridge','forest'):
        model = FitnessModel(kind,seed=11).fit(parts['train'])
        models[kind] = model
        validation[kind] = metrics(parts['validation'],model.predict(parts['validation'].key)[0])
    chosen = max(validation,key=lambda k:validation[k]['spearman'])
    # Only after choosing on validation do we score the untouched test partition.
    test = {kind:metrics(parts['test'],model.predict(parts['test'].key)[0]) for kind,model in models.items()}
    pred = models[chosen].predict(parts['test'].key)[0]
    frame = parts['test'].copy()
    frame['predicted_log1p'] = pred
    frame['predicted_fitness'] = np.maximum(0,np.expm1(pred))
    frame.to_csv(OUT/'test_predictions.csv',index=False)
    joblib.dump(models[chosen],OUT/'model.joblib')
    joblib.dump(models['forest'],OUT/'forest.joblib')
    result = {'selected_on_validation':chosen,'validation':validation,'test':test,
              'features':'4 × (20 one-hot + hydropathy + volume + charge) = 92',
              'target':'log1p(published fitness)',
              'forest':{'trees':96,'min_samples_leaf':2,'max_features':.8,'seed':11},
              'ridge':{'alpha':10.},
              'evolution_model':'forest, predeclared for uncertainty-aware acquisition; independent of baseline selection',
              'top_k_definition':'k=20; overlap with true Top-20; precision among true test top-decile separately reported',
              'generalization':'Random interpolation across four sites; does not demonstrate unseen-site/protein generalization.'}
    (OUT/'metrics.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    return result

def run_trial(parts, seed=11, rounds=3, k=10, max_mutations=3, methods=METHODS, progress=None, use_llm=False):
    if rounds not in range(1,6) or not 1<=k<=20:
        raise ValueError('rounds must be 1..5; k must be 1..20')
    results, traces = [],[]
    catalogue = parts['pool'].key.tolist()  # NO fitness in agent catalogue
    initial_best = float(parts['train'].fitness.max())
    threshold = float(parts['pool'].fitness.quantile(.9))  # reporter only, never passed to policy
    for method in methods:
        observed = parts['train'].copy()
        oracle = VirtualOracle(parts['pool'])
        incumbent = initial_best
        for round_no in range(1,rounds+1):
            if progress:
                progress(f'{LABELS[method]} / round {round_no}/{rounds}')
            model = FitnessModel('forest',seed=seed).fit(observed)
            rows, trace = recommend(observed,catalogue,model,method,k,seed+round_no,max_mutations,
                                   use_llm=use_llm and method in ('rule_agent','knowledge_agent'))
            selected = [r['key'] for r in rows]
            measured = oracle.measure(selected)
            true = measured.set_index('key').fitness.to_dict()
            for row in rows:
                row.update({'fitness':float(true[row['key']]),'prediction_error':float(row['predicted_fitness']-true[row['key']]),
                            'method':method,'round':round_no,'seed':seed})
            scores = measured.fitness.to_numpy()
            incumbent = max(incumbent,float(scores.max()))
            label = ('知识增强 LLM Agent' if method=='knowledge_agent' else 'LLM Agent') if use_llm and method in ('rule_agent','knowledge_agent') else LABELS[method]
            results.append({'method':method,'label':label,'seed':seed,'round':round_no,'n_new':k,
                'n_observed':len(observed)+k,'round_mean':float(scores.mean()),'round_best':float(scores.max()),
                'best_so_far':incumbent,'initial_best':initial_best,'gain_over_initial':incumbent-initial_best,
                'top_decile_hit_rate':float(np.mean(scores>=threshold)),'eligible_count':trace['eligible_count'],
                'mean_mutation_count':float(np.mean([r['n_mutations'] for r in rows])), 'recommendations':rows})
            traces.append({'method':method,'seed':seed,'round':round_no,**trace})
            observed = pd.concat([observed,measured],ignore_index=True)  # feedback only AFTER batch selection
    return results,traces

def aggregate(results):
    df = pd.DataFrame([{k:v for k,v in row.items() if k!='recommendations'} for row in results])
    out = []
    for (method,r),g in df.groupby(['method','round'],sort=False):
        row = {'method':method,'label':str(g.label.iloc[0]),'round':int(r),'n_seeds':len(g)}
        for metric in ('best_so_far','round_mean','round_best','top_decile_hit_rate','gain_over_initial','mean_mutation_count'):
            row[metric+'_mean'] = float(g[metric].mean())
            row[metric+'_std'] = float(g[metric].std(ddof=1)) if len(g)>1 else 0.
        out.append(row)
    return out

def run_experiments(seeds=(11,29,47),rounds=3,k=10,progress=print,use_llm=False):
    parts = load_partitions()
    results,traces = [],[]
    for seed in seeds:
        if progress:
            progress(f'seed={seed}',flush=True) if progress is print else progress(f'seed={seed}')
        r,t = run_trial(parts,seed,rounds,k,progress=progress,use_llm=use_llm)
        results.extend(r)
        traces.extend(t)
    summary = aggregate(results)
    manifest = json.loads(MANIFEST.read_text(encoding='utf-8'))
    config = {'seeds':list(seeds),'rounds':rounds,'k':k,'initial_observations':len(parts['train']),
        'measurement_budget_per_method':rounds*k,'pool_size':len(parts['pool']),'max_mutations_knowledge':3,
        'policy_hyperparameters':'Predeclared, no test/pool label tuning',
        'oracle':'Measured assay pool only; candidate catalogue has no fitness; selected labels then added to training.',
        'test':'Held out from iterative loop, selection and oracle.',
        'replicate_note':'Shared initial split; seeds vary RF bootstrap and random policy, not independent datasets. SD is descriptive.',
        'llm_executed':use_llm,'llm_note':('LLM structured planning with a deterministic label-free shortlist; API generation may not be exactly reproducible.' if use_llm else 'No API credentials. Rule-agent ablation only; no evidence about LLM scientific reasoning.'),
        'limitations':['Closed measured-pool screening, not de novo wet-lab validation.',
            'Knowledge cap changes search space; composite strategy ablation, not isolated property-prior effect.',
            'Cumulative best cannot decrease by definition; assess batch means/hit rates too.',
            'RF tree spread is uncalibrated and may miss shared model bias.']}
    artifact = {'manifest':manifest,'config':config,'summary':summary,'trials':results}
    OUT.mkdir(exist_ok=True)
    prefix='llm_' if use_llm else ''
    (OUT/f'{prefix}experiment.json').write_text(json.dumps(artifact,ensure_ascii=False,indent=2),encoding='utf-8')
    (OUT/f'{prefix}agent_traces.json').write_text(json.dumps(traces,ensure_ascii=False,indent=2),encoding='utf-8')
    pd.DataFrame(summary).to_csv(OUT/f'{prefix}summary.csv',index=False)
    recommendations = [r for trial in results for r in trial['recommendations']]
    pd.DataFrame(recommendations).to_csv(OUT/f'{prefix}recommendations.csv',index=False)
    graph = [{'source':aa,'relation':'has_property','target':GROUPS[aa]} for aa in AA]
    for pos in POSITIONS:
        graph.append({'source':str(pos),'relation':'is_position_of','target':'GB1'})
    for r in recommendations:
        for pos,w,a in zip(POSITIONS,WT_KEY,r['key']):
            if w!=a:
                mut = f'{w}{pos}{a}'
                graph.extend([{'source':r['key'],'relation':'contains','target':mut},
                              {'source':mut,'relation':'occurs_at','target':str(pos)}])
        graph.append({'source':r['key'],'relation':'measured_fitness','target':str(r['fitness'])})
    (OUT/f'{prefix}knowledge_graph.json').write_text(json.dumps(graph,ensure_ascii=False,indent=2),encoding='utf-8')
    from .analysis import recommendation_analysis
    recommendation_analysis(artifact,parts['pool'],OUT,prefix)
    return artifact
