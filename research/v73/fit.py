import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
import pandas as pd,numpy as np
from lightgbm import LGBMClassifier,LGBMRegressor
R=Path(__file__).resolve().parent;P=R.parent
d=pd.read_csv(P/'v72/all.csv',parse_dates=['time'])
z=pd.read_csv(P/'v72/pred.csv');z=z[(z.end==120)&z.delay.isin([0,15])]
x=pd.read_parquet(P/'v72/features.parquet')
q=pd.read_csv(R/'tick.csv');print(len(q),q.tie.sum(),q.lag.max(),q.lag.gt(61).sum())
assert len(q)==123720 and not q.duplicated(['id','delay','band']).any()
t=q.merge(d[['id','date','event','side','year','time','focus','status','base','Avg','segment']],on='id').merge(z[['id','delay','alert','orig','special']],on=['id','delay'],how='left')
t['valid']=(~t.tie)&(t.lag<=61)
t['origExit']=np.where(t.side==1,t.long,t.short)
out=[]
for (j,k),h in t.groupby(['delay','band']):
 F=x[x.delay==j].set_index('id').loc[h.id].dropna(axis=1,how='all').drop(columns='delay').reset_index(drop=True)
 X=np.c_[F.values,h.minEdge,h.lastEdge,h.D,pd.get_dummies(h['shape']).values.astype(float)]
 Y=h['first'].values
 for yr in range(2021,2026):
  tr=(h.valid&(h.time+pd.Timedelta(seconds=7262)<pd.Timestamp(str(yr),tz='UTC'))).values
  te=h.year.values==yr
  assert not set(h.id[tr])&set(h.id[te])
  kw=dict(n_estimators=45,num_leaves=7,min_child_samples=90,learning_rate=.05,n_jobs=3,verbosity=-1,random_state=73)
  m=LGBMClassifier(**kw).fit(X[tr],Y[tr])
  a=h[te].copy()
  for c,p in zip(m.classes_,m.predict_proba(X[te]).T):a[{1:'pu',0:'pn',-1:'pdn'}[c]]=p
  mask=tr&(Y!=0)
  a['timeHat']=LGBMRegressor(**kw).fit(X[mask],h.minute.values[mask]).predict(X[te])
  out.append(a)
 print(j,k)
v=pd.concat(out).fillna({'pn':0})
v['dir']=np.where(v.pu>=v.pdn,1,-1)
v['pred']=np.where(v.dir==1,v.long,v.short)
v['conf']=abs(v.pu-v.pdn)
v['action']=(v.alert>=.6)&(v['conf']>=.10)&(np.maximum(v.pu,v.pdn)>v.pn)
v['ruleSide']=np.where(v['shape']=='failed',-v.side,v.side)
v['struct']=np.where(v.ruleSide==1,v.long,v.short)
assert np.allclose(v.pu+v.pdn+v.pn,1) and v.alert.notna().all()
v.to_csv(R/'oos.csv',index=False)
d.to_csv(R/'signals.csv',index=False)
print(len(v),v.valid.sum())
