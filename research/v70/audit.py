from pathlib import Path
import pandas as pd,numpy as np,pyarrow.parquet as pq
R=Path(__file__).resolve().parent
d=pd.read_csv(R/'results.csv',parse_dates=['time'])
g=d[d.focus];p=np.load(R/'paths.npz')
assert set(g.id)==set(pd.read_csv(R.parent/'v69/positive.csv').id) and d.id.nunique()==len(d)==12395
assert d.year.between(2016,2025).all()
assert np.allclose(d.base.dropna(),d.loc[d.base.notna(),'n120'])
for r in g.dropna(subset=['base']).itertuples():
 a=p[str(r.id)]
 assert len(a)==121 and np.isclose(a[-1],r.base) and a.min()>=r.mae-1e-7 and a.max()<=r.mfe+1e-7
for m,h in d[d.base.isna()].groupby(d.time.dt.strftime('%Y-%m')):
 t=pq.read_table(R.parent/f'ticks/development/{m}.parquet',columns=['timestamp'],use_threads=False)['timestamp'].to_numpy().astype('int64')
 if m=='2021-03':t=np.sort(np.r_[t,pd.read_parquet(R.parent/'r3_run/recovered.parquet').time])
 for r in h.itertuples():
  ms=r.time.value//1000000+1000;i,j=t.searchsorted([ms,ms+7200000],'right')
  if j<len(t) and t[i]-ms<=60000 and t[j]-ms-7200000<=60000:
   gap=np.diff(t[i:j+1]).max()/1000;assert gap>120
   if r.focus: print(r.id,gap)
  else: print('endpoint',r.id)
print(d.filter(regex='Min$').count());print(g.n120.mean(),g.n120.nsmallest(183).mean())
