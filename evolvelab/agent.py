"""Auditable workflow: evidence -> hypotheses -> design -> model -> critic.

Default is a deterministic rule agent. Optional LLM planning is a distinct,
explicitly enabled mode. Explanations are evidence summaries, not private CoT.
"""
from itertools import product
import json
import os
import urllib.request
import numpy as np
from .domain import POSITIONS, WT_KEY, GROUPS, sequence, mutations, mutation_count, conservative_fraction, validate_key

METHODS = ('random','model','rule_agent','knowledge_agent')
LABELS = {'random':'随机筛选','model':'模型直接推荐','rule_agent':'规则 Agent','knowledge_agent':'知识增强规则 Agent','llm_agent':'LLM Agent（需 API）'}

def analyze(observed):
    """Marginal associations from observed MULTI mutants; never causal single-site effects."""
    scores = np.log1p(observed.fitness.to_numpy(float))
    overall = float(scores.mean())
    sites = []
    for i,pos in enumerate(POSITIONS):
        rows = []
        for aa in sorted(set(k[i] for k in observed.key)):
            mask = observed.key.str[i].eq(aa).to_numpy()
            count = int(mask.sum())
            effect = float((scores[mask].mean()-overall)*count/(count+8))
            rows.append({'aa':aa,'n':count,'association_log':round(effect,5),'property':GROUPS[aa]})
        rows.sort(key=lambda x:(-x['association_log'],x['aa']))
        sites.append({'position':pos,'wild_type':WT_KEY[i],'residues':rows,'caveat':'边际相关，含背景混杂与上位性，不能解释为单点因果效应。'})
    top = observed.nlargest(5,'fitness')[['key','fitness']].to_dict('records')
    return {'n_observed':len(observed),'top_observed':top,'sites':sites,'summary':'基于已揭晓实验的 log1p fitness，样本量/(样本量+8) 收缩位点相关性。'}

def generate_candidates(evidence, catalogue, knowledge=False, max_mutations=3):
    choices = []
    for i,site in enumerate(evidence['sites']):
        aa = [r['aa'] for r in site['residues'][:6]]
        if WT_KEY[i] not in aa:
            aa.append(WT_KEY[i])
        choices.append(aa)
    proposals = {''.join(c) for c in product(*choices)}
    result = [k for k in catalogue if k in proposals and (not knowledge or mutation_count(k)<=max_mutations)]
    return result

def llm_plan(evidence, knowledge=False, max_mutations=3, candidate_options=None):
    """OpenAI-compatible chat API. Strict validation; no silent rule fallback."""
    if os.getenv('LLM_ENABLED') != '1':
        raise ValueError('真实 LLM 尚未启用；设置 LLM_ENABLED=1 和服务端 LLM 配置。')
    key = os.getenv('LLM_API_KEY','')
    model = os.getenv('LLM_MODEL','')
    if not model:
        raise ValueError('Missing LLM_MODEL.')
    prompt = {'task':'Propose 20-100 GB1 four-letter variant keys. Return JSON only: {"hypothesis": "brief evidence-grounded summary", "keys": ["VDGV"]}. Do not invent measured fitness. The four letters are residues at positions 39,40,41,54.',
        'observed_evidence':evidence,
        'measurable_candidate_options':candidate_options,
        'candidate_instruction':'Choose keys only from the provided label-free options; return 20-100 where possible. Options are a deterministic shortlist, not the complete sequence space.',
        'constraints':{'alphabet':'ACDEFGHIKLMNPQRSTVWY','max_mutations_from_VDGV':max_mutations if knowledge else 4,
                       'knowledge':'Prefer conservative substitutions as a soft prior; epistasis can reverse marginal effects.' if knowledge else 'No property-based prior.'}}
    body = {'model':model,'messages':[{'role':'system','content':'You are a protein engineering hypothesis planner. Separate associations from causal claims.'},{'role':'user','content':json.dumps(prompt,ensure_ascii=False)}],'temperature':.2,'response_format':{'type':'json_object'}}
    base = os.getenv('LLM_BASE_URL','https://api.openai.com/v1').rstrip('/')
    req = urllib.request.Request(base+'/chat/completions',data=json.dumps(body).encode(),
        headers={'Content-Type':'application/json', **({'Authorization':'Bearer '+key} if key else {})})
    with urllib.request.urlopen(req,timeout=60) as r:
        response = json.load(r)
    content = json.loads(response['choices'][0]['message']['content'])
    if not isinstance(content,dict) or not isinstance(content.get('hypothesis'),str) or not isinstance(content.get('keys'),list) or not 1<=len(content['keys'])<=100:
        raise ValueError('Invalid LLM JSON schema.')
    keys = list(dict.fromkeys(validate_key(k) for k in content['keys']))
    if candidate_options is not None and not set(keys)<=set(candidate_options):
        raise ValueError('LLM selected a key outside its supplied label-free catalogue.')
    if knowledge:
        keys = [k for k in keys if mutation_count(k)<=max_mutations]
    return keys, {'provider_model':model,'request':prompt,'response':content}

def recommend(observed, catalogue, model, method='knowledge_agent', k=10, seed=11, max_mutations=3,
              use_llm=False):
    if method not in METHODS:
        raise ValueError('Unknown recommendation method.')
    if not 1<=k<=50 or not 1<=max_mutations<=4:
        raise ValueError('Invalid batch size or mutation limit.')
    if not isinstance(catalogue,list) or any(not isinstance(x,str) for x in catalogue):
        raise TypeError('Catalogue must be list[str], with no hidden labels.')
    known = set(observed.key)
    available = sorted(set(catalogue)-known)
    knowledge = method == 'knowledge_agent'
    evidence = analyze(observed)
    eligible = available
    llm_audit = None
    fallback = False
    if method in ('rule_agent','knowledge_agent'):
        if use_llm:
            options = generate_candidates(evidence,available,knowledge,max_mutations)
            if len(options)<k:
                options = [x for x in available if not knowledge or mutation_count(x)<=max_mutations]
            # At most 400 label-free options: deterministic prompt budget, no hidden scoring.
            options = options[:400]
            proposed,llm_audit = llm_plan(evidence,knowledge,max_mutations,options)
            eligible = sorted(set(proposed)&set(available))
        else:
            eligible = generate_candidates(evidence,available,knowledge,max_mutations)
        if len(eligible)<k:
            if use_llm:
                raise ValueError(f'LLM 仅生成 {len(eligible)} 个可测候选；请扩大提案或使用开放序列预测，未自动回退。')
            fallback = True
            eligible = [x for x in available if not knowledge or mutation_count(x)<=max_mutations]
    if len(eligible)<k:
        raise ValueError(f'Only {len(eligible)} eligible unmeasured candidates; requested {k}.')
    mean,std = model.predict(eligible)
    acquisition = mean.copy()
    if method in ('rule_agent','knowledge_agent'):
        acquisition += .35*std
        if knowledge:
            acquisition += .05*np.array([conservative_fraction(x) for x in eligible])
    if method == 'random':
        selected = np.random.default_rng(seed).choice(len(eligible),size=k,replace=False).tolist()
    elif method == 'model':
        selected = np.argsort(-acquisition,kind='stable')[:k].tolist()
    else:
        # Greedy batch diversity, with only top-500 acquisition candidates shortlisted.
        pending = np.argsort(-acquisition,kind='stable')[:500].tolist()
        selected = [pending.pop(0)]
        while len(selected)<k:
            def diversity(i):
                return min(sum(a!=b for a,b in zip(eligible[i],eligible[j])) for j in selected)/4
            best = max(pending,key=lambda i:(acquisition[i]+.08*diversity(i),-i))
            selected.append(best)
            pending.remove(best)
    rows = []
    for rank,i in enumerate(selected,1):
        key = eligible[i]
        changed = mutations(key)
        associations = [f"{p}{a} (n={next(r['n'] for r in evidence['sites'][j]['residues'] if r['aa']==a)})"
                        for j,(p,w,a) in enumerate(zip(POSITIONS,WT_KEY,key)) if w!=a and any(r['aa']==a for r in evidence['sites'][j]['residues'])]
        if method == 'random':
            reason = '在同一未知候选池中等概率抽样；预测值仅用于结果记录，不参与选取。'
        elif method == 'model':
            reason = '按预测 log1p fitness 从高到低选择；不使用位点假设或知识规则。'
        else:
            reason = ('LLM 假设提案，经确定性模型评分与批次多样性筛选。' if use_llm else '从历史位点相关性前六残基组合，按预测值+0.35×树间离散度与批次多样性筛选。')
            reason += '支持证据：'+(', '.join(associations) or '保留野生型残基')+'。'
            if knowledge:
                reason += f'知识约束：≤{max_mutations} 处突变；同类替换比例 {conservative_fraction(key):.0%}（软先验）。'
        rows.append({'rank':rank,'key':key,'sequence':sequence(key),'mutations':':'.join(changed) or 'WT',
            'n_mutations':mutation_count(key),'predicted_log1p':float(mean[i]),
            'predicted_fitness':float(max(0,np.expm1(mean[i]))),'uncertainty_log':float(std[i]),
            'acquisition':float(acquisition[i]),'reason':reason,
            'critic':'树间标准差未经校准；边际证据可能被上位性反转，必须通过实验验证。'})
    trace = {'mode':'llm' if use_llm else 'rules','method':method,'steps':[
        {'module':'Data Analyst','result':f'读取 {len(observed)} 条已揭晓实验与 Top-5。'},
        {'module':'Hypothesis Generator','result':'LLM 输出结构化提案。' if use_llm else '使用收缩后的位点边际相关性构建可检验假设。'},
        {'module':'Mutation Designer','result':f'未知公共池 {len(available)}；符合本方法提案/知识规则 {len(eligible)}。'},
        {'module':'Fitness Evaluator','result':'只接收序列，调用训练模型；隐藏 fitness 未传入。'},
        {'module':'Scientific Critic','result':'验证标准氨基酸、位点、去重、突变数和批次多样性；不保证预测改善。'}],
        'evidence':evidence,'available_count':len(available),'eligible_count':len(eligible),
        'fallback_to_eligible_pool':fallback,'knowledge_enabled':knowledge,'llm_audit':llm_audit,
        'constraints_note':'知识增强改变可选空间；对照是整套策略消融，不能把差异归因于单条知识。'}
    return rows,trace
