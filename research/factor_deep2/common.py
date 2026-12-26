from guard import *
import os
os.environ['OMP_NUM_THREADS']='4'
os.environ['MKL_NUM_THREADS']='4'
import torch as t,numpy as np,pandas as pd
from torch import nn
from sklearn.linear_model import Ridge
guard()
assert t.cuda.is_available()
print(t.__version__,t.cuda.get_device_name())
path=ROOT/'micro_study/opportunities.parquet'
assert sha(path)=='e55afcb6469924f2ed7e06076e099fe94bb5942d43cdc5aa6aebea2ff23d8bb2'
d=pd.read_parquet(path)
idx=d.index
assert idx.year.min()==2016 and idx.year.max()==2025 and idx.is_unique and idx.is_monotonic_increasing
cols='move Eret Jret Xret ti10 ti60 ti300 eff asym last peak'.split()
f=d[cols].copy()
for k in ['n10','n60','n300','age','gap']:f['log'+k]=np.log1p(d[k])
f['surge']=np.log((d.n60+1)*5/(d.n300+1))
f['recovery']=d.peak-d['last']
f['divergence']=d.Xret-d.move
f['accel']=d.ti10-d.ti300
f['abs_move']=d.move.abs()
f['hour_sin']=np.sin(idx.hour*np.pi/12)
f['hour_cos']=np.cos(idx.hour*np.pi/12)
f['weekday']=idx.dayofweek
f['missing']=f.isna().sum(axis=1)
f.replace([np.inf,-np.inf],np.nan,inplace=True)
base=f.to_numpy(dtype=np.float32)
ends=np.where((idx.to_series().diff(7)==pd.Timedelta(minutes=105)).values & (idx.hour<16))[0]
ix=ends[:,None]+np.arange(-7,1)
ts=idx[ends]
horizons=[3600,7200,14400]
target=np.stack([((d['b'+str(h)]+d['a'+str(h)])/(d.b0+d.a0)-1)*10000 for h in horizons],axis=1)
y=target[ends]

def split(yr):
    train=(ts.year<yr-1)&np.isfinite(y).all(1)
    disc=train&(ts.year<yr-2)
    val=train&(ts.year==yr-2)
    test=(ts.year>=yr-1)&(ts.year<=yr+1)
    assert ts[disc].max()+pd.Timedelta(hours=5)<ts[val].min() and ts[train].max()+pd.Timedelta(hours=5)<ts[test].min()
    return train,disc,val,test

