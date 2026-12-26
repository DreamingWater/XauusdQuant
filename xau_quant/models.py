"""Factories create fresh, independent estimators for every fold."""
from typing import Protocol
import numpy as np
from .data import require

class Predictor(Protocol):
    def fit(self,x,y): ...
    def predict(self,x): ...

REGISTRY={}
def register(name, factory):
    require(name not in REGISTRY and callable(factory),'Duplicate or invalid factory')
    REGISTRY[name]=factory

def make(name,**params):
    if name not in REGISTRY:raise ValueError('Unknown model: '+name)
    return REGISTRY[name](**params)

def ridge(alpha=10.):
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import Ridge
    return make_pipeline(StandardScaler(),Ridge(alpha=alpha))

def tree(kind,**params):
    from sklearn.multioutput import MultiOutputRegressor
    if kind=='xgb':
        from xgboost import XGBRegressor as Est
        opts=dict(max_depth=2,tree_method='hist')
    else:
        from lightgbm import LGBMRegressor as Est
        opts=dict(num_leaves=5,verbosity=-1)
    opts.update(n_estimators=32,n_jobs=1,random_state=17)
    opts.update(params)
    return MultiOutputRegressor(Est(**opts))

register('ridge',ridge)
register('xgboost',lambda **kw:tree('xgb',**kw))
register('lightgbm',lambda **kw:tree('lgb',**kw))

class Ensemble:
    def __init__(self,names=('ridge','xgboost')):
        require(bool(names) and 'ensemble' not in names,'Invalid ensemble')
        self.models=[make(n) for n in names]
    def fit(self,x,y):
        for model in self.models:model.fit(x,y)
        return self
    def predict(self,x):
        return np.mean([m.predict(x) for m in self.models],axis=0)
register('ensemble',Ensemble)

def decide(values,threshold=0.):
    p=np.asarray(values)
    require(p.ndim==2 and p.shape[1]==2 and np.isfinite(p).all() and threshold>=0,'Expected two net returns')
    return np.where(p.max(axis=1)>threshold,np.sign(p[:,0]-p[:,1]),0).astype(int)

class SequenceNet:
    """Torch extension for fixed (batch,time,features) tensors supplied by a plugin."""
    @staticmethod
    def build(features,kind='lstm',hidden=16):
        import torch
        from torch import nn
        require(kind in ('lstm','transformer'),'Unsupported sequence model')
        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.proj=nn.Linear(features,hidden)
                self.pos=nn.Parameter(torch.randn(1,256,hidden)*.01)
                self.layer=(nn.LSTM(hidden,hidden,batch_first=True) if kind=='lstm'
                    else nn.TransformerEncoderLayer(hidden,2,hidden*2,batch_first=True))
                self.out=nn.Linear(hidden,2)
            def forward(self,x):
                h=self.proj(x)+self.pos[:,:x.shape[1]]
                z=self.layer(h)
                if kind=='lstm':z=z[0]
                return self.out(z[:,-1])
        return Net()


def catboost(**params):
    from catboost import CatBoostRegressor
    options=dict(loss_function='MultiRMSE',iterations=32,depth=3,random_seed=17,
                 thread_count=1,verbose=False,allow_writing_files=False,has_time=True)
    options.update(params)
    return CatBoostRegressor(**options)
register('catboost',catboost)
