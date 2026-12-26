from pathlib import Path
import numpy as np,pandas as pd,sys,pyarrow.parquet as pq
R=Path(__file__).resolve().parent;P=R.parent;sys.path.insert(0,str(P/'factor_deep3'))
from guard import guard
guard()
d=pd.read_csv(P/'v70/results.csv',parse_dates=['time'])
x=pd.read_parquet(R/'x.parquet')
times=d.time.iloc[x.id].reset_index(drop=True)+pd.to_timedelta(x.minute,unit='m')
rows=[]
for m,h in times.groupby(times.dt.strftime('%Y-%m')):
 assert '2016-01'<=m<='2025-12'
 q=pq.read_table(P/'ticks/development'/(m+'.parquet'),columns=['timestamp','bid','ask'],use_threads=False)
 t,b,a=[q[k].to_numpy().astype('int64' if k=='timestamp' else 'int32',copy=False) for k in q.column_names]
 if m=='2021-03':
  z=pd.read_parquet(P/'r3_run/recovered.parquet');t=np.r_[t,z.time];order=np.argsort(t,kind='stable');t=t[order];b=np.r_[b,z.bid][order];a=np.r_[a,z.ask][order]
 for idx,end in zip(h.index,h.array.asi8//1000000):
  i,j=t.searchsorted([end-300000,end])
  if j-i<3:continue
  mid=(b[i:j]+a[i:j])*.5;v=np.diff(mid)*1e4/mid[0];s=x.side.iat[idx];sp=(a[i:j]-b[i:j])*1e4/mid[0]
  rows.append([idx,s*np.sign(v).mean(),abs(v).max(),sp.mean(),sp.std(),np.mean(v[1:]*v[:-1]),np.std(np.diff(t[i:j])),s*v.sum()/(abs(v).sum()+.01),s*v[-20:].sum(),np.sqrt(v@v)])
 del q,t,b,a
 if m.endswith('12'):print(m);guard()
pd.DataFrame(rows,columns='idx imbalance jump spread sd autocov spacing efficiency impulse rv'.split()).set_index('idx').reindex(x.index).to_parquet(R/'tick.parquet')
