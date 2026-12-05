"""Descriptive recommendation analysis; never used to tune candidate selection."""
import json
import pandas as pd
from .data import ROOT,load_partitions
from .domain import POSITIONS,WT_KEY,GROUPS

def recommendation_analysis(artifact, pool_frame, output_dir=None, prefix=''):
    rows=pd.DataFrame([r for trial in artifact['trials'] for r in trial['recommendations']])
    if rows.empty:
        raise ValueError('No recommendations available for analysis.')
    positions,residues=[],[]
    for method,g in rows.groupby('method',sort=False):
        for i,(pos,wt) in enumerate(zip(POSITIONS,WT_KEY)):
            mutated=g.key.str[i].ne(wt)
            pool_rate=float(pool_frame.key.str[i].ne(wt).mean())
            rate=float(mutated.mean())
            positions.append({'method':method,'position':pos,'wild_type':wt,'n_recommendations':len(g),
                'n_mutated':int(mutated.sum()),'mutation_rate':rate,'pool_mutation_rate':pool_rate,
                'rate_ratio_vs_pool':rate/pool_rate if pool_rate else None})
            for aa,n in g.key.str[i].value_counts().items():
                residues.append({'method':method,'position':pos,'aa':aa,'is_mutation':aa!=wt,
                                 'property':GROUPS[aa],'count':int(n),'fraction':int(n)/len(g)})
    order=(rows.groupby(['method','n_mutations'],sort=True).agg(n_recommendations=('key','size'),
           n_unique_variants=('key','nunique'),mean_fitness=('fitness','mean'),best_fitness=('fitness','max'),
           mean_predicted_fitness=('predicted_fitness','mean')).reset_index())
    result={'position_analysis':positions,'residue_analysis':residues,'mutation_order_descriptive':order.to_dict('records'),
        'notes':['Only four prespecified assay positions can change; frequency is not discovery of new key positions.',
                 'Counts include repeated selection across seeds; seeds share one initial data split.',
                 'Pool is the common public catalogue; knowledge policy uses a restricted subset, so enrichment is descriptive.',
                 'Mutation-order groups have unequal counts and selection bias; this is NOT an equal-budget single/double/multi-mutant optimization experiment.']}
    if output_dir is not None:
        output_dir.mkdir(parents=True,exist_ok=True)
        for name,records in [('position_analysis',positions),('residue_analysis',residues),('mutation_order_descriptive',result['mutation_order_descriptive'])]:
            pd.DataFrame(records).to_csv(output_dir/f'{prefix}{name}.csv',index=False)
        (output_dir/f'{prefix}recommendation_analysis.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    return result

def analyze_saved():
    out=ROOT/'outputs'
    artifact=json.loads((out/'experiment.json').read_text(encoding='utf-8'))
    return recommendation_analysis(artifact,load_partitions()['pool'],out)
