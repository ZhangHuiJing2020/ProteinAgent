"""Same-origin API/frontend with optional shared demo login. No LLM keys sent to browser."""
from concurrent.futures import ThreadPoolExecutor
import json
import threading
import uuid
import os
import joblib
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from .data import ROOT, MANIFEST, load_partitions
from .domain import WT, WT_KEY, POSITIONS, key_from_sequence, key_from_mutations, validate_key
from .experiment import OUT, run_trial, aggregate
from .agent import METHODS, LABELS, recommend
from .access import access_control

app = FastAPI(title='EvolveLab GB1',version='0.1.0')
app.middleware('http')(access_control)
pool = ThreadPoolExecutor(max_workers=1)
jobs = {}
job_lock = threading.Lock()

def read_json(path):
    if not path.exists():
        raise HTTPException(503,'实验产物未生成。请先运行 python -m evolvelab.cli all。')
    return json.loads(path.read_text(encoding='utf-8'))

@app.get('/api/health')
def health():
    return {'status':'ok','artifacts_ready':(OUT/'experiment.json').exists(),'llm_enabled':os.getenv('LLM_ENABLED')=='1'}

@app.get('/api/overview')
def overview():
    return {'manifest':read_json(MANIFEST),'metrics':read_json(OUT/'metrics.json'),
            'methods':LABELS,'wt_sequence':WT,'wt_key':WT_KEY,'positions':POSITIONS,
            'llm_enabled':os.getenv('LLM_ENABLED')=='1','knowledge':read_json(ROOT/'knowledge/rules.json')}

@app.get('/api/results')
def results():
    return read_json(OUT/'experiment.json')

@app.get('/api/traces')
def traces():
    return read_json(OUT/'agent_traces.json')

class PredictRequest(BaseModel):
    value: str = Field(min_length=1,max_length=200)

@app.post('/api/predict')
def predict(req: PredictRequest):
    try:
        value = req.value.strip().upper()
        key = validate_key(value) if len(value)==4 else key_from_sequence(value) if len(value)==len(WT) else key_from_mutations(value)
        from .domain import sequence, mutations
        model = joblib.load(OUT/'forest.joblib')
        mean,std = model.predict([key])
        import numpy as np
        parts = load_partitions()
        measured = parts['train'].loc[parts['train'].key==key,'fitness']
        return {'key':key,'sequence':sequence(key),'mutations':':'.join(mutations(key)) or 'WT',
                'predicted_fitness':float(max(0,np.expm1(mean[0]))),'predicted_log1p':float(mean[0]),
                'uncertainty_log':float(std[0]),'known_initial_fitness':None if measured.empty else float(measured.iloc[0]),
                'note':'仅用初始训练集 RF 预测；不披露未知池或测试集标签。离散度不是置信区间。'}
    except ValueError as e:
        raise HTTPException(422,str(e)) from e
    except FileNotFoundError as e:
        raise HTTPException(503,'模型未训练。请先运行训练流程。') from e

class RecommendRequest(BaseModel):
    method: str = 'knowledge_agent'
    k: int = Field(default=10,ge=1,le=20)
    max_mutations: int = Field(default=3,ge=1,le=4)
    use_llm: bool = False

@app.post('/api/recommend')
def recommend_api(req: RecommendRequest):
    try:
        if req.use_llm and req.method not in ('rule_agent','knowledge_agent'):
            raise ValueError('LLM 只用于 Agent 模式。')
        parts = load_partitions()
        model = joblib.load(OUT/'forest.joblib')
        rows,trace = recommend(parts['train'],parts['pool'].key.tolist(),model,req.method,req.k,11,req.max_mutations,req.use_llm)
        return {'recommendations':rows,'trace':trace,'note':'从初始观测出发的未测候选预测，未调用虚拟实验器。'}
    except (ValueError,TypeError) as e:
        raise HTTPException(422,str(e)) from e
    except FileNotFoundError as e:
        raise HTTPException(503,'数据或模型缺失，请先运行完整流程。') from e
    except Exception as e:
        # Avoid returning auth headers or secrets from provider errors.
        raise HTTPException(502,f'Agent 执行失败：{type(e).__name__}；请检查服务端配置与日志。') from e

class ExperimentRequest(BaseModel):
    seed: int = Field(default=11,ge=0,le=100000)
    rounds: int = Field(default=3,ge=1,le=5)
    k: int = Field(default=10,ge=1,le=20)

def execute_job(job_id,req):
    def update(message):
        with job_lock:
            jobs[job_id]['message'] = message
    try:
        parts = load_partitions()
        results,traces = run_trial(parts,req.seed,req.rounds,req.k,progress=update)
        result = {'config':{'seeds':[req.seed],'rounds':req.rounds,'k':req.k,'llm_executed':False},
                  'manifest':read_json(MANIFEST),'summary':aggregate(results),'trials':results,'traces':traces}
        with job_lock:
            jobs[job_id].update(status='completed',message='完成',result=result)
    except Exception as e:
        with job_lock:
            jobs[job_id].update(status='failed',message=f'{type(e).__name__}: {e}')

@app.post('/api/experiments',status_code=202)
def create_experiment(req: ExperimentRequest):
    with job_lock:
        if any(x['status']=='running' for x in jobs.values()):
            raise HTTPException(409,'已有实验运行中，请等待完成。')
        job_id = uuid.uuid4().hex
        # Bound memory: keep newest 20 jobs only.
        while len(jobs)>=20:
            jobs.pop(next(iter(jobs)))
        jobs[job_id] = {'status':'running','message':'准备数据','result':None}
    pool.submit(execute_job,job_id,req)
    return {'job_id':job_id,'status':'running'}

@app.get('/api/experiments/{job_id}')
def get_job(job_id: str):
    with job_lock:
        if job_id not in jobs:
            raise HTTPException(404,'未知或已过期实验。')
        return dict(jobs[job_id])

DOWNLOADS = {'recommendations.csv':'recommendations.csv','summary.csv':'summary.csv',
             'experiment.json':'experiment.json','agent_traces.json':'agent_traces.json','report.pdf':'pdf/experiment_report.pdf'}

@app.get('/api/download/{name}')
def download(name: str):
    if name not in DOWNLOADS:
        raise HTTPException(404,'Unknown export')
    path = OUT/DOWNLOADS[name]
    if not path.exists():
        raise HTTPException(404,'Export not generated')
    return FileResponse(path,filename=name)

app.mount('/',StaticFiles(directory=ROOT/'frontend',html=True),name='frontend')
