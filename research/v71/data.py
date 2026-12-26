import pandas as pd,numpy as np
from pathlib import Path
R=Path(__file__).resolve().parent;P=R.parent
d=pd.read_csv(P/'v70/results.csv',parse_dates=['time'])
assert d.year.between(2016,2025).all() and np.array_equal(d.id,np.arange(12395))
g=pd.read_parquet(P/'r7_run/grid.parquet')
m=pd.read_parquet(P/'bars_checked/train_2016_2025/M5.parquet').set_index('available_utc')
assert g.index.max().year==m.index.max().year==2025
c=(m.bid_close+m.ask_close)/2
b=c.rolling(20).std();mid=c.rolling(20).mean()
a=pd.DataFrame(dict(price=c,spread=(m.ask_close-m.bid_close)*1e4/c,ticks=np.log1p(m.ticks),bw=b/mid*40000,expand=b/b.shift(3),slope=mid.pct_change(3)*1e4,pos=(c-mid)/b,body=(c-(m.bid_open+m.ask_open)/2)*1e4/c,span=(m.bid_high-m.bid_low)*1e4/c))
for h in [3,12,48]:
 a['ret'+str(h)]=c.pct_change(h)*1e4
 a['vol'+str(h)]=c.pct_change().rolling(h).std()*1e4
T=d.time.to_numpy()[:,None]+np.array([pd.Timedelta(minutes=i*5) for i in range(25)])
t=pd.DatetimeIndex(T.ravel());q=g.reindex(t+pd.Timedelta(seconds=1))
B,A=[q[k].values.reshape(T.shape) for k in ['bid','ask']]
S=d.side.values[:,None];entry=np.where(S>0,A[:,:1],B[:,:1]);mult=S*20000/(A[:,:1]+B[:,:1])
y=(np.where(S>0,B,A)-entry)*mult-3
lag=q.when.values.reshape(T.shape)-t.asi8.reshape(T.shape)/1e6
print(np.nanmin(lag),np.nanmax(lag))
ok=d.base.notna().values&((lag>1000)&(lag<=61000)).all(1)
assert np.allclose(y[ok,-1],d.base[ok])
x=a.reindex(t).reset_index(drop=True)
obs=(x.price.values.reshape(T.shape)*1000-entry)*mult-3-x.spread.values.reshape(T.shape)/2
f=pd.read_csv(P/'v69/features.csv');assert (f.id==d.id).all()
rows=[]
for j in [1,2,3,4,6,9,12,18]:
 z=pd.concat([f,x.iloc[j::25].reset_index(drop=True).drop(columns='price').add_prefix('m_')],axis=1)
 v=obs[:,1:j+1];r=np.diff(np.c_[y[:,0],v],axis=1)
 z['minute']=5*j;z['side']=d.side;z['now']=v[:,-1];z['peak']=v.max(1);z['floor']=v.min(1);z['give']=z.peak-z['now'];z['last']=r[:,-1];z['acc']=r[:,-1]-r[:,max(0,j-2)];z['er']=r.sum(1)/(abs(r).sum(1)+.01);z['up']=(r>0).mean(1);z['age']=j-1-v.argmax(1)
 rows.append(z)
X=pd.concat(rows,ignore_index=True).replace([np.inf,-np.inf],np.nan).fillna(-999)
print('missing', (X==-999).sum().sum(),ok.sum(),d.focus[ok].sum())
X.to_parquet(R/'x.parquet');np.savez(R/'grid.npz',y=y,ok=ok,obs=obs,lag=lag)

