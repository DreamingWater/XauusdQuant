from pathlib import Path
import pandas as pd,numpy as np
from lightgbm import LGBMClassifier
R=Path(__file__).resolve().parent;P=R.parent
d=pd.read_csv(P/'v74/signals.csv',parse_dates=['time'])
assert d.year.between(2016,2025).all() and len(d)==12395
d.to_csv(R/'signals.csv',index=False)
f=pd.read_parquet(R/'tick.parquet')
v=pd.read_csv(P/'v74/events.csv').merge(f,on=['id','band'],validate='1:1').merge(d[['id','time','year','event','focus','segment','date','alert','base','Avg','origExit']],on='id')
assert len(v)==29127 and np.allclose(v.net,v.net1000-3) and np.allclose(v.spreadBP,v.cost-3)
assert np.array_equal(v.accel,v.y120)
v['high']=v.alert>=.6
a=pd.read_csv(P/'v74/oos.csv')
v=v.merge(a[['id','band','safe','extendP']],on=['id','band'],how='left')
z=pd.read_csv(P/'v72/pred.csv');v=v.merge(z[(z.delay==15)&(z.end==120)][['id','orig']],on='id',how='left')
base='minute D direction squeeze ticks overshoot adverse width impulse'.split()
tick=[k for k in f if k.startswith('f')]
out=[]
for k,b in v.groupby('band'):
 for yr in range(2021,2026):
  tr=(b.time+pd.Timedelta(seconds=7262)<pd.Timestamp(str(yr),tz='UTC')).values
  te=b.year.values==yr
  r=b[te].copy()
  for h in ['30','60','120','300']:
   for name,cols in [('simple',base),('tick',base+tick)]:
    X=b[cols].to_numpy();y=b['y'+h].values
    model=LGBMClassifier(n_estimators=42,num_leaves=6,max_depth=4,min_child_samples=60,n_jobs=3,learning_rate=.05,random_state=75,verbosity=-1)
    model.fit(X[tr],y[tr])
    r[name+h]=model.predict_proba(X[te])[:,1]
    r[name+'Cut'+h]=np.quantile(model.predict_proba(X[tr])[:,1],.8)
  out.append(r)
 print(k)
o=pd.concat(out).sort_values(['id','band'])
assert len(o)==18713 and o.alert.notna().all()
o.to_csv(R/'oos.csv',index=False);print(o.groupby('band')[['y30','y60','y120','y300']].mean())
