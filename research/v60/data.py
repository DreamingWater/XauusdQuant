from pathlib import Path
import numpy as np,pandas as pd,sys
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R.parent/'factor_deep3'))
from guard import guard
guard()
x=pd.read_parquet(R.parent/'bars_checked/train_2016_2025/M5.parquet')
x=x[x.full_minutes&x.in_23h_window&~x.ambiguous_open&~x.ambiguous_close]
T=pd.DatetimeIndex(x.available_utc);assert T.is_unique and T.is_monotonic_increasing
i=np.flatnonzero((T.minute==0)&(T.year<=2025));i=i[i>=12];i=i[(T[i]-T[i-12]==pd.Timedelta(hours=1))&(T[i].year==T[i-12].year)]
w=np.stack([(x['bid_'+k]+x['ask_'+k]).values/2 for k in ['open','high','low','close']],1)[i[:,None]+np.arange(-12,1)]
g=pd.read_csv(R.parent/'v59_probe/results.csv')
v=np.load(R.parent/'v59/data.npz')
assert np.array_equal(pd.DatetimeIndex(g.time).asi8,v['T'])
y=T[i].year.values
def labels(w,cut=None):
 p=np.column_stack([w[:,1,0],w[:,1:,3]])
 d=np.diff(p);m=abs(d);eff=abs(d.sum(1))/m.sum(1).clip(1e-9)
 power=np.linalg.norm(d,axis=1)/p[:,0]*1e4
 beat=(m*np.arange(1,13)).sum(1)/m.sum(1).clip(1e-9)
 if cut is None:cut=np.quantile(power[y<=2023],[1/3,2/3])
 return np.stack([np.digitize(eff,[.13,.36]),np.digitize(power,cut),np.digitize(beat,[5.9,7.1])],1),cut
if __name__=='__main__':
 l,cut=labels(w)
 print(cut,[(a,len(l[y==a])) for a in range(2016,2026)],np.isfinite(w).all())
 np.savez(R/'batch.npz',w=w,y=y,ts=T[i].asi8,l=l,cut=cut,visual=v['A'][:,-13:],vy=g.year.values,vl=g.Lmix.values)
