from pathlib import Path
import pandas as pd,numpy as np
from lightgbm import LGBMClassifier
R=Path(__file__).resolve().parent;P=R.parent
d=pd.read_csv(P/'v71/signals.csv',parse_dates=['time']);n=len(d)
assert np.array_equal(d.id,np.arange(12395)) and d.year.between(2016,2025).all()
g=pd.read_parquet(P/'r7_run/grid.parquet');m=pd.read_parquet(P/'bars_checked/train_2016_2025/M5.parquet').set_index('available_utc')
assert g.index.max().year==m.index.max().year==2025
a=pd.read_parquet(P/'v71/x.parquet');tk=pd.read_parquet(P/'v71/tick.parquet')
q=[g.reindex(d.time+pd.Timedelta(minutes=5*i,seconds=1)) for i in range(25)]
A,B=[np.stack([v[k].values for v in q],1) for k in ['ask','bid']];M=(A+B)/2
ok=d.status.isin(['history','test']).values
assert np.isfinite(M[ok]).all()
f=pd.read_csv(P/'v69/features.csv');assert f.id.equals(d.id)
f=f.drop(columns='id');f['side']=d.side;f['state']=d.state
c=(m.bid_close+m.ask_close)/2;s=d.side.values;edge=np.where(s>0,d.hi,d.lo)
out=[];xx=[]
for j in range(4):
 t=d.time+pd.Timedelta(minutes=j*5)
 x=f.copy()
 for h in [3,12,48]:
  x['r'+str(h)]=c.pct_change(h).reindex(t).values*1e4
  x['v'+str(h)]=c.pct_change().rolling(h).std().reindex(t).values*1e4
 x['breakDist']=(c.reindex(t).values-edge)*s/edge*1e4
 x['reentry']=(x.breakDist<0).astype(int)
 if j:
  l=a.minute==5*j;assert np.array_equal(a.id[l],d.id)
  x=pd.concat([x,a.loc[l,'m_spread':].reset_index(drop=True),tk[l].reset_index(drop=True).add_prefix('tick_')],axis=1)
  x=x.loc[:,~x.columns.duplicated()]
  for u in range(1,j+1):
   v=m.reindex(d.time+pd.Timedelta(minutes=5*u))
   x['bar'+str(u)]=s*(v.bid_close-v.bid_open).values/v.bid_open.values*1e4
   x['range'+str(u)]=(v.bid_high-v.bid_low).values/v.bid_open.values*1e4
 xx.append(x.assign(id=d.id,delay=j*5))
 X=x.to_numpy(float)
 for end in [j+3,j+6,j+12,24]:
  r=(M[:,j+1:end+1]/M[:,j,None]-1)*1e4
  big=np.max(abs(r),axis=1)>=20;up=M[:,end]>M[:,j]
  res=d[['id','year','event','side','focus','state','date','period']].copy()
  res['delay']=j*5;res['end']=end*5;res['big']=big;res['up']=up
  res['long']=(B[:,end]-A[:,j])*1e4/M[:,j]-3
  res['short']=(B[:,j]-A[:,end])*1e4/M[:,j]-3
  res['orig']=np.where(s>0,res.long,res.short)
  for yr in range(2021,2026):
   tr=ok&(d.time+pd.Timedelta(seconds=7262)<pd.Timestamp(str(yr),tz='UTC')).values
   te=ok&(d.year.values==yr);v=res[te].copy()
   def fit(y,mask):
    model=LGBMClassifier(n_estimators=48,num_leaves=7,min_child_samples=90,learning_rate=.05,n_jobs=3,verbosity=-1,random_state=72)
    return model.fit(X[mask],y[mask]).predict_proba(X[te])[:,1]
   v['alert']=fit(big,tr);v['direct']=fit(up,tr);v['special']=fit(up,tr&big)
   out.append(v)
  print(j,end,flush=True)
pd.concat(out).to_csv(R/'pred.csv',index=False)
pd.concat(xx).to_parquet(R/'features.parquet')
d.to_csv(R/'all.csv',index=False)
