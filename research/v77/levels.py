from pathlib import Path
import pandas as pd,numpy as np,sys,hashlib,json
R=Path(__file__).resolve().parent;P=R.parent;sys.path.insert(0,str(R/'ref'))
for f in (R/'ref').rglob('*.py'):
 b=f.read_bytes();assert hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()==next(i['sha'] for i in json.loads((R/'tree.json').read_text())['tree'] if i['path']==f.relative_to(R/'ref').as_posix())
from src.srlab.detectors import V3Fusion,V3Params
from src.srlab.base import Ctx
from src.srlab.data import atr_series
from src.srlab.pivots import zigzag
from functools import lru_cache
def read(n):
 m=pd.read_parquet(P/f'bars_checked/train_2016_2025/M{n}.parquet')
 m=m[m.full_minutes&m.in_23h_window&~m.ambiguous_close&~m.ambiguous_open].set_index('available_utc')
 a=pd.DataFrame({k:(m['bid_'+k]+m['ask_'+k])/2 for k in ['open','high','low','close']});a['volume']=m.ticks
 assert a.index.max().year==2025
 return a
def agg(n):
 g=m.resample(n,closed='right',label='right')
 a=g.agg(dict(open='first',high='max',low='min',close='last',volume='sum'))
 return a[g.size()>=(4 if n=='1h' else 16)]
m=read(15);frames=[read(5),m,agg('1h'),agg('4h')]
def prepare(a):
 o,h,l,c,v=a.to_numpy(float).T;atr=atr_series(h,l,c,14)
 return o,h,l,c,v,atr,zigzag(h,l,atr,k_atr=2.)
data=list(map(prepare,frames));model=V3Fusion(p=V3Params())
d=pd.read_csv(P/'v76/states.csv',parse_dates=['time'],low_memory=False)
d=d[(d.time.dt.hour.isin([8,12,15]))&(d.time.dt.minute==0)]
@lru_cache(128)
def piv(n,j):
 o,h,l,c,v,atr,z=data[n];u=z.view_at(j,max_lookback=160)
 assert (u.confirm_idx<=j).all();return u.price
rows=[]
for ix,r in enumerate(d.itertuples()):
 ids=[a.index.searchsorted(r.time,'right')-1 for a in frames]
 if min(ids)<30:continue
 j=ids[1];o,h,l,c,v,atr,z=data[1];w=atr[j];px=c[j];assert abs(px-r.close)<1e-6
 ctx=Ctx('XAUUSD',j,o[:j+1],h[:j+1],l[:j+1],c[:j+1],v[:j+1],w,.001,atr[:j+1],z.view_at(j,max_lookback=600))
 levels=model.detect(ctx)
 ps=[piv(n,jj) for n,jj in enumerate(ids)]
 for s in [1,-1]:
  def near(vals):
   a=np.asarray(vals);a=a[(px-a)*s>.3*w]
   return a[np.argmin(abs(px-a))] if len(a) else np.nan
  p=ps[1];hist=c[j-95:j+1];bins=np.round((px-hist)/w*2)*s
  u,count=np.unique(bins[bins>=1],return_counts=True)
  dense=px-s*w*.5*u[count.argmax()] if len(u) else np.nan
  cand=[a for a in levels if (px-a.center)*s>.3*w and a.kind==('support' if s==1 else 'resistance')]
  level=max(cand,key=lambda a:a.score).center if cand else np.nan
  recent=p[(px-p)*s>.3*w];cl=near([a for a in recent if sum(abs(recent-a)<.5*w)>=2])
  flip=near([a for a in ps[1] if a in z.view_at(j,160).price[z.view_at(j,160).kind==s] and np.any((hist[:-1]-a)*s<-.3*w) and (px-a)*s>.3*w])
  for name,val in [('H2',r.bottom if s==1 else r.top),('H8',r.lo if s==1 else r.hi),('V3',level),('Pivot',cl),('Density',dense),('ATR',px-s*w),('Flip',flip)]:
   dist=(px-val)*s/w
   if not .3<dist<=6:continue
   flags=[int(np.any(abs(arr-val)<=.8*w)) for arr in ps]
   rows.append([r.time,s,name,val,px,w,dist,*flags])
 if ix%1000==0:print(ix,len(rows))
pd.DataFrame(rows,columns='time side method level price atr distance M5 M15 H1 H4'.split()).to_csv(R/'levels.csv',index=False)
