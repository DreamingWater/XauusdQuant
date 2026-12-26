from pathlib import Path
import numpy as np,pandas as pd,sys
O=Path(__file__).resolve().parent;P=O.parent
sys.path[:0]=[str(P/'v77g'),str(P/'v77d12')]
from current_guard import guard
guard()
a=pd.read_csv(P/'v78d/events.csv')
assert a.year.between(2016,2025).all() and len(a)==2279
if __name__=='__main__':
 m=pd.read_parquet(P/'v77d0/exact/M5.parquet')
 assert m.index.year.min()==2016 and m.index.year.max()==2025
 c=m.close.shift();m['atr']=pd.concat([m.high-m.low,(m.high-c).abs(),(m.low-c).abs()],axis=1).max(axis=1).rolling(14).mean()
 m.index=m.index.asi8//1000000
 b=pd.read_parquet(P/'bars_checked/train_2016_2025/M5.parquet')
 assert b.available_utc.dt.year.between(2016,2025).all()
 b=b[b.full_minutes&b.in_23h_window&~b.ambiguous_open&~b.ambiguous_close].copy()
 b.index=b.available_utc.astype('int64')//1000000
 b['atr']=m.atr;b['mid']=(b.bid_close+b.ask_close)/2;b['spread']=b.ask_close-b.bid_close
 b['volBP']=b.atr/b.mid*10000;b['costATR']=(b.spread+.0003*b.mid)/b.atr
 b['body']=(b.mid-(b.ask_open+b.bid_open)/2)/b.atr
 b=b[(b.spread>0)&(b.atr>0)]
 print(len(b),len(b.index.intersection(a.D)),flush=True)
 assert np.allclose(m.atr.loc[a[a.quality].D],a[a.quality].M5_atr)
 b=b[~b.index.isin(a.D)]
 pools=dict(tuple(b.groupby([b.available_utc.dt.year,b.available_utc.dt.hour])))
 rng=np.random.default_rng(78051);rows=[]
 for r in a[a.quality].itertuples():
  rows.append([r.key,0,r.D,r.side,r.M5_atr,r.volBP,r.costATR,r.bodyATR,r.mid])
  u=pools.get((r.year,r.D//3600000%24))
  if u is None:continue
  days=abs(u.index//86400000-r.D//86400000)
  dv=abs(np.log(u.volBP/r.volBP));dc=abs(np.log(u.costATR/r.costATR))
  ok=(days>=1)&(days<=90)&(dv<=np.log(1.25))&(dc<=np.log(1.25))
  v=u.loc[(dv+dc+days*.001)[ok].nsmallest(12).index]
  for j,i in enumerate(rng.permutation(len(v))[:5]):
   q=v.iloc[i];rows.append([r.key,j+1,q.name,r.side,q.atr,q.volBP,q.costATR,r.side*q.body,q.mid])
 d=pd.DataFrame(rows,columns='key draw D side atr vol cost body mid'.split())
 print(d.groupby('key').size().value_counts())
 d.to_csv(O/'frozen.csv',index=False)
 guard()
