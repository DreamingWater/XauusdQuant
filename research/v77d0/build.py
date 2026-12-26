from pathlib import Path
import os,sys,hashlib,json
for name in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[name]='1'
import pandas as pd,numpy as np
R=Path(__file__).resolve().parent;P=R.parent
sys.path[:0]=[str(P/'factor_deep3'),str(P/'v77/ref')]
from guard import guard
from src.srlab.detectors import V3Fusion,V3Params,find_peaks_simple
from src.srlab.base import Ctx,PivotView
from src.srlab.data import atr_series
from src.srlab.pivots import zigzag
TF=['M5','M15','H1','H4','D1']
class Model(V3Fusion):
 def _candidates(self,loc,px,price,kind,atr,min_d,quota,cap):
  chosen=super()._candidates(loc,px,price,kind,atr,min_d,quota,cap)
  peaks=set(find_peaks_simple(loc,min_distance=min_d))
  self.real[kind]={float(px[i]) for i in chosen if i in peaks}
  return chosen
def bars():
 for f in (P/'v77/ref').rglob('*.py'):
  b=f.read_bytes();assert hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()==next(i['sha'] for i in json.loads((P/'v77/tree.json').read_text())['tree'] if i['path']==f.relative_to(P/'v77/ref').as_posix())
 for n in [15,5]:
  m=pd.read_parquet(P/f'bars_checked/train_2016_2025/M{n}.parquet')
  assert m.available_utc.dt.year.between(2016,2025).all()
  m=m[m.full_minutes&m.in_23h_window&~m.ambiguous_close&~m.ambiguous_open].set_index('available_utc')
  d=pd.DataFrame({k:(m['bid_'+k]+m['ask_'+k])/2 for k in ['open','high','low','close']});d['vol']=m.ticks
  assert d.index.is_monotonic_increasing and d.index.is_unique
  d.to_parquet(R/f'M{n}.parquet')
 idx=d.index;ny=idx.tz_convert('America/New_York').tz_localize(None)
 for key,k in [('H1',1),('H4',4),('D1',24)]:
  t=((ny-pd.Timedelta(hours=17)).ceil(f'{k}h')+pd.Timedelta(hours=17)).tz_localize('America/New_York').tz_convert('UTC')
  g=d.groupby(t)
  a=g.agg(dict(open='first',high='max',low='min',close='last',vol='sum'))
  expected=np.where(a.index.tz_convert('America/New_York').hour==21,36,48) if k==4 else (12 if k==1 else 276)
  a=a[(g.size()>=np.ceil(.95*expected))&a.index.isin(idx)]
  assert a.index.year.max()==2025
  a.to_parquet(R/(key+'.parquet'))
 for key in TF:
  b=pd.read_parquet(R/(key+'.parquet'));print(key,len(b),b.index.min(),b.index.max())
def state(k):
 df=pd.read_parquet(R/(k+'.parquet'))
 o,h,l,c,v=df.to_numpy(dtype=float).T
 atr=atr_series(h,l,c,14);z=zigzag(h,l,atr,k_atr=2.)
 assert np.all(np.diff(z.confirm_idx)>=0) and np.all(np.diff(z.idx)>=0)
 return df,(o,h,l,c,v),atr,z
def detect(st,j,model):
 df,raw,atr,z=st
 sl=slice(z.idx.searchsorted(j-600),z.confirm_idx.searchsorted(j,'right'))
 u=PivotView(*(getattr(z,k)[sl] for k in ['idx','price','kind','confirm_idx','leg_atr']))
 ctx=Ctx('XAUUSD',j,*(x[:j+1] for x in raw),atr[j],.001,atr[:j+1],u)
 model.real={}
 return model.detect(ctx)
def worker(job):
 key,y=job;dest=R/f'{key}_{y}.parquet'
 if dest.exists():return str(dest)
 global cache
 if not cache or key!=cache[0]:cache=(key,state(key))
 st=cache[1];df,raw,atr,z=st
 model=Model(p=V3Params());rows=[]
 for j in np.flatnonzero(df.index.year==y):
  if j<29 or atr[j]<=0:continue
  res=detect(st,j,model)
  for a in res:
   rows.append((j,1 if a.kind=='support' else -1,a.center,a.low,a.high,a.score,a.center in model.real[a.kind],a.meta['n_events'],a.meta['n_hold'],atr[j]))
 b=pd.DataFrame(rows,columns='j side center low high score peak events held atr'.split())
 tmp=dest.with_suffix('.tmp');b.to_parquet(tmp,index=False);tmp.replace(dest)
 return key,y,len(b)
cache=None
if __name__=='__main__':
 from concurrent.futures import ProcessPoolExecutor
 import msvcrt
 guard();lock=open(R/'run.lock','a+b');msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
 if not (R/'D1.parquet').exists():bars()
 jobs=[(k,y) for k in TF[::-1] for y in range(2016,2026) if not (R/f'{k}_{y}.parquet').exists()]
 with ProcessPoolExecutor(max_workers=6) as ex:
  for i,x in enumerate(ex.map(worker,jobs)):
   print(x,flush=True)
   if i%10==9:guard()
