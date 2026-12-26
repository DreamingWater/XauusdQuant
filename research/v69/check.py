import sys,joblib,warnings,numpy as np,pandas as pd
from pathlib import Path
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R.parent/'factor_deep3'))
from guard import guard
guard();warnings.filterwarnings('ignore')
x=pd.read_csv(R/'features.csv',index_col=0,float_precision='round_trip');d=pd.read_csv(R/'signals.csv',index_col=0,float_precision='round_trip',parse_dates=['time','asof'])
assert (d['asof']<d.time).all() and d.time.is_unique and d.year.max()==2025
for y,g in d[d.year>=2019].groupby('year'):
 ms=joblib.load(R/f'{y}.joblib');assert len(ms)==9
 for k,m in ms.items():
  z=x.loc[g.index];a=m.predict(z) if k.endswith('n120') else m.predict_proba(z)[:,1]
  assert np.allclose(g[k],a,atol=1e-5)
 if y>=2021:
  hist=d[d.time<pd.Timestamp(str(y),tz='UTC')-pd.Timedelta(days=7)]
  assert (g.R50==(g.ploss<=hist.ploss.median())).all()
p=d[d.year>=2021];days=pd.read_csv(R/'daily.csv')
assert len(p)==days.raw.sum() and p.R50.sum()==days.R50.sum()
old=pd.read_parquet(R.parent/'v65/outcomes.parquet').query('h==120')
g=d[d.rep==1];assert np.allclose(old.sort_values('signal').net,g.n120,equal_nan=True)
print(p[p.pn120>0][['n120','loss','win','pn120']].mean())
print(p.groupby('R50')[['loss','win','n120']].mean())
print(p[p.R50].groupby([p.year>=2024,'side']).n120.agg(['size','mean']))
print(p.groupby([p.year>=2024,'side']).n120.agg(['size','mean']))
guard()
