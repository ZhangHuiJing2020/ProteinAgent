import numpy as np
from scipy.stats import spearmanr, pearsonr
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error
from .domain import AA, HYDRO, VOLUME, validate_key

def features(keys):
    keys = list(keys)
    out = np.zeros((len(keys),4*(20+3)),dtype=np.float32)
    for row,key in enumerate(keys):
        validate_key(key)
        for i,a in enumerate(key):
            offset = i*23
            out[row,offset+AA.index(a)] = 1
            out[row,offset+20:offset+23] = (HYDRO[a]/4.5,VOLUME[a]/230.,(1 if a in 'KR' else -1 if a in 'DE' else 0))
    return out

class FitnessModel:
    """RF tree dispersion is an acquisition heuristic, NOT a calibrated confidence interval."""
    def __init__(self, kind='forest', seed=11):
        self.kind = kind
        self.model = (RandomForestRegressor(n_estimators=96,min_samples_leaf=2,max_features=.8,n_jobs=-1,random_state=seed)
                      if kind == 'forest' else Ridge(alpha=10.))

    def fit(self, frame):
        self.model.fit(features(frame.key),np.log1p(frame.fitness.to_numpy(float)))
        return self

    def predict(self, keys):
        x = features(keys)
        if self.kind == 'forest':
            votes = np.asarray([t.predict(x) for t in self.model.estimators_])
            return votes.mean(0), votes.std(0)
        return self.model.predict(x), np.zeros(len(x))

def metrics(frame, pred_log, k=20):
    y = frame.fitness.to_numpy(float)
    ylog = np.log1p(y)
    p = np.maximum(0,np.expm1(pred_log))
    k = min(k,len(y))
    pi = np.argsort(-pred_log,kind='stable')[:k]
    yi = np.argsort(-y,kind='stable')[:k]
    threshold = float(np.quantile(y,.9))
    def corr(fn,a,b):
        result = float(fn(a,b).statistic)
        return result if np.isfinite(result) else 0.
    return {'spearman':corr(spearmanr,y,pred_log),'pearson_raw':corr(pearsonr,y,p),
        'mse_log1p':float(mean_squared_error(ylog,pred_log)), 'mse_raw':float(mean_squared_error(y,p)),
        'top20_overlap':len(set(pi)&set(yi))/k,'top20_precision_top_decile':float(np.mean(y[pi]>=threshold)),
        'top20_mean_fitness':float(y[pi].mean()),'top_decile_threshold':threshold,'n':len(y)}
