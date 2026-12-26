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

# completed New York sessions only
def history():
    file=ROOT/'bars_checked/train_2016_2025/M15.parquet'
    assert sha(file)=='2d5a5d7c2644b59f6bb8f7f9419045d3ec6c6c993c4e67902f1f9a782fc8ba89'
    bars=pd.read_parquet(file)
    assert bars.index.year.min()==2016 and bars.index.year.max()==2025
    w=bars[bars.in_23h_window&bars.full_minutes&~bars.same_ms_conflict].copy()
    key=(w.index.tz_convert('America/New_York').tz_localize(None)+pd.Timedelta(hours=6)).normalize()
    w['r2']=np.log(w.bid_close/w.bid_open)**2
    w['spr']=(w.ask_close/w.bid_close-1)*10000
    day=w.groupby(key).agg(o=('bid_open','first'),h=('bid_high','max'),l=('bid_low','min'),c=('bid_close','last'),rv=('r2','sum'),spread=('spr','median'),n=('ticks','size'),ticks=('ticks','sum'),end=('available_utc','max'))
    stop=(day.index+pd.Timedelta(hours=17)).tz_localize('America/New_York').tz_convert('UTC')
    assert (day.end<=stop).all()
    last=stop.searchsorted(ts,side='left')-1
    pos=last[:,None]+np.arange(-19,1)
    assert (stop[last[last>=0]]<ts[last>=0]).all()
    ar=lambda v:np.where(pos>=0,v.to_numpy()[pos],np.nan)
    gold=d.price.values[ends,None]
    assert gold.min()>100
    hi=ar(day.h);lo=ar(day.l);cl=ar(day.c);op=ar(day.o)
    H=np.stack([1e4*np.log(cl/op),1e4*np.log(hi/lo),1e4*np.log(gold/cl),(cl-lo)/(hi-lo+.0001),1e4*np.sqrt(ar(day.rv)),ar(day.spread),np.log1p(ar(day.ticks)),ar(day.n)/92,1e4*np.log(gold/hi),1e4*np.log(gold/lo)],axis=2).astype('f')
    named={}
    for k in (1,5,20):
        mx=hi[:,-k:].max(1);mn=lo[:,-k:].min(1)
        named.update({f'{k}dRet':np.log(gold[:,0]/op[:,-k])*1e4,f'{k}dRange':np.log(mx/mn)*1e4,f'{k}dLoc':(gold[:,0]-mn)/(mx-mn+.0001),f'{k}dVol':np.sqrt(np.sum(H[:,-k:,4]**2,1)),f'{k}dSpread':H[:,-k:,5].mean(1)})
    hist=pd.DataFrame(named,index=ts)
    quality=pd.DataFrame(dict(asof=ts,stop=stop[last],oldest=day.index[pos[:,0].clip(0)],ready=pos[:,0]>=0,short=(ar(day.n)<70).sum(1)))
    assert quality[quality['asof'].dt.year>=2019].ready.all()
    return H,hist,quality,day
def labels():
    vals=[]
    for h in horizons:
        b=d.b0;a=d.a0;u=d['b'+str(h)];v=d['a'+str(h)]
        vals.append(np.stack([((u+v)/(a+b)-1)*1e4,(u-a)*2e4/(a+b)-3,(b-v)*2e4/(a+b)-3],1)[ends])
    return np.stack(vals,axis=1)

