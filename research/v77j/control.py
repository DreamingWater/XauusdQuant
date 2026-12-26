from pathlib import Path
import sys,pandas as pd,numpy as np
O=Path(__file__).resolve().parent;P=O.parent
sys.path.insert(0,str(P/'v77g'))
from current_guard import guard
guard()
from sklearn.linear_model import Ridge,LogisticRegression
from sklearn.ensemble import ExtraTreesRegressor,ExtraTreesClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
files=sorted(O.glob('20??-??.csv'));assert len(files)==120
t=pd.concat([v for p in files if len(v:=pd.read_csv(p))],ignore_index=True)
keys=['uid','h','delay']
d=pd.read_csv(P/'v77i/paths.csv').merge(t,on=keys,validate='1:1')
assert len(d)==16404 and d.year.between(2016,2025).all()
assert np.allclose(d.timed,d.pnl) and np.allclose(d.mfe,d.high.clip(lower=0)) and np.allclose(d.mae,(-d.low).clip(lower=0))
assert (d.entry==d.enter).all() and (d.end<=d.leave).all() and (d.end>=d.entry).all()
assert np.allclose(d.loc[d.barrier==0,'bracket'],d.loc[d.barrier==0,'timed'])
assert ((d.barrier!=1)|(d.mfe>=d.atr)).all() and ((d.barrier!=-1)|(d.mae>=.5*d.atr)).all()
d=d.merge(pd.read_csv(P/'v77h/features.csv')[['uid','periods','last','eff','body','pull','approach','recover','force']],on='uid',validate='m:1')
d['distance']=(d.mid-d.level)*d.side/d.atr
d['hour']=pd.to_datetime(d.decision,unit='ms').dt.hour
d['weekday']=pd.to_datetime(d.decision,unit='ms').dt.weekday
d['vol']=1e4*d.atr/d.mid;d['friction']=(d.spread+.0003*d.mid)/d.atr
features='side periods hour weekday vol friction distance move last eff body pull approach recover force'.split()
assert d.loc[d.ready,features].notna().all().all()
d=d.sort_values(['decision','uid'])

d=d[d.ready&(d.delay==1000)].copy()
d['fixed']=d.pnl/d.atr;d['stop']=d.bracket/d.atr
rows=[]
out=pd.read_csv(O/'predictions.csv').set_index(['h','uid'])
for h,g in d.groupby('h'):
 for year in range(2020,2026):
  u=g[(g.year<year)&(g.leave<pd.Timestamp(str(year),tz='UTC').value//1000000)]
  v=g[g.year==year]
  cols=['vol','friction','hour','weekday'];regs=['fav','bad','fixed','stop']
  sc=StandardScaler()
  X=sc.fit_transform(u[cols]);Z=sc.transform(v[cols])
  p=ExtraTreesRegressor(n_estimators=48,max_depth=5,min_samples_leaf=40,random_state=77,n_jobs=1).fit(X,u[regs]).predict(Z)
  for j,k in enumerate(regs):
   y=v[k].values
   f=out.loc[h].loc[v.uid,'trees'+k].values
   rows.append([h,year,k,((y-p[:,j])**2).sum(),((y-f)**2).sum()])
a=pd.DataFrame(rows,columns='h year target basic full'.split())
a['better']=a.full<a.basic
z=a.groupby(['h','target']).sum().reset_index()
z['gain']=100*(1-z.full/z.basic)
z[['h','target','gain','better']].to_csv(O/'control.csv',index=False)
print(z[['h','target','gain','better']].round(3))
guard()
