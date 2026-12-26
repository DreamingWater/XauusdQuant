from pathlib import Path
import sys,pandas as pd,numpy as np,joblib,warnings
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R.parent/'factor_deep3'))
from guard import guard
guard();warnings.filterwarnings('ignore',message='X does not have valid feature names.*')
x=pd.read_csv(R/'features.csv',index_col='id',float_precision='round_trip');d=pd.read_csv(R/'pred.csv',index_col='id',parse_dates=['time','waitTime'])
d['date']=d.time.dt.date
assert len(d)==1312 and d.year.max()==2025 and not set(x)&set(['wait','move','entry','exit','net120','status','adverse'])
for year,g in d.groupby('year'):
 models=joblib.load(R/f'{year}.joblib');assert len(models)==27
 for k,m in models.items():
  u=x.loc[g.index];v=m.predict_proba(u)[:,1] if hasattr(m,'predict_proba') else m.predict(u)
  assert np.allclose(g[k],v,atol=1e-5)
t=pd.read_csv(R/'trades.csv');assert not t.duplicated(['strategy','date']).any()
assert (d.c5<=d.c15).all() and (d.c15<=d.c30).all() and (d.c30+d.invalid<=1).all()
rng=np.random.default_rng(671);rows=[]
for k in ['LR','LGB','XGB']:
 a=t[t.strategy==k+'_main'];p=d[(d[k+'_net120']>3)&(d[k+'_win']>=.45)].drop_duplicates('date')
 assert list(a.id)==list(p.index)
 total=np.zeros(20000)
 for (year,e),g in a.groupby(['year','E']):
  u=d[(d.year==year)&(d.E==e)].net120.values
  total+=rng.choice(u,(20000,len(g))).sum(1)
 total/=len(a)
 rows.append([k,len(a),p[k+'_net120'].mean(),p.net120.mean(),total.mean(),np.mean(total<=p.net120.mean()),p.net120[p.net120>0].mean(),p.net120[p.net120<=0].mean()])
r=pd.DataFrame(rows,columns='model n expected actual random percentile win loss'.split());print(r.round(2));r.to_csv(R/'compare.csv',index=False)
guard()

