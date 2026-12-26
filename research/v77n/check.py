from pathlib import Path
import numpy as np,pandas as pd,sys
O=Path(__file__).resolve().parent
sys.path.insert(0,str(O.parent/'v77g'))
from current_guard import guard
guard()
s=pd.read_csv(O/'summary.csv')
a=pd.read_csv(O/'nav.csv')
assert len(s)==50 and s.positive.max()==0
for r in s.itertuples():
 g=a[(a.tag==r.tag)&(a.delay==r.delay)]
 v=100000+((g.close-g.price)*g.side-g.fee).cumsum()
 assert len(g)==r.n and np.allclose(g.nav,v,rtol=0,atol=1e-6) and np.isclose(v.iloc[-1]-100000,r.net)
 assert np.isclose((v.cummax().clip(lower=100000)-v).max(),r.dd)
 assert (g.entry>g.exit.shift().fillna(0)).all()
 assert set(g.year)==set(range(2016,2026))
x=pd.read_csv(O/'events.csv')
x=x[(x.kind=='hour')&(x['rand']==0)&(x.state=='fake')&x.ok]
lag=np.maximum(x.entry-x.D-1000,x.exit-x.D-1801000)
for lim in [5000,30000,120000]:
 last=0;vals=[]
 for b in x[lag<=lim].itertuples():
  if b.D>last:last=b.exit;vals.append(b.net)
 print(lim,len(vals),np.mean(vals))
 if lim==5000:assert np.isclose(sum(vals),s.net.iloc[0])
print(pd.read_csv(O/'process.csv')[['feature','on','gross','paid','net']].round(3))
guard()
