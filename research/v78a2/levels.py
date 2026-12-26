from pathlib import Path
import numpy as np,pandas as pd,sys
O=Path(__file__).resolve().parent;P=O.parent
sys.path[:0]=[str(P/'v77g'),str(P/'v77/ref')]
from current_guard import guard
from src.srlab.detectors import V3Fusion,V3Params,find_peaks_simple
from src.srlab.base import Ctx,PivotView
from src.srlab.pivots import zigzag
class Model(V3Fusion):
 def _candidates(self,loc,px,price,kind,atr,min_d,quota,cap):
  chosen=super()._candidates(loc,px,price,kind,atr,min_d,quota,cap)
  peaks=set(find_peaks_simple(loc,min_distance=min_d))
  self.real[kind]={float(px[i]) for i in chosen if i in peaks}
  return chosen
model=Model(p=V3Params())
def frame(tf):
 m=pd.read_parquet(P/'v77d0/exact'/(tf+'.parquet'))
 assert m.index.year.min()>=2016 and m.index.year.max()==2025 and m.index.is_unique and m.index.is_monotonic_increasing
 o,h,l,c,v=m.to_numpy(dtype=float).T
 tr=np.maximum(h-l,np.maximum(abs(h-np.r_[o[0],c[:-1]]),abs(l-np.r_[o[0],c[:-1]])))
 A=pd.Series(tr).rolling(14).mean().values
 assert np.allclose(A[13:],np.convolve(tr,np.ones(14)/14,'valid'),rtol=0,atol=1e-9)
 return m.index.asi8//1000000,(o,h,l,c,v),A
def detect(raw,A,z,j):
 ids=np.flatnonzero((z.idx>=j-600)&(z.confirm_idx<=j)&(z.idx<z.confirm_idx))
 u=PivotView(*(getattr(z,k)[ids] for k in ['idx','price','kind','confirm_idx','leg_atr']))
 ctx=Ctx('XAUUSD',j,*(x[:j+1] for x in raw),A[j],.001,A[:j+1],u)
 model.real={}
 return model.detect(ctx),u
def piv(raw,A):
 z=zigzag(raw[1][13:],raw[2][13:],A[13:],k_atr=2.)
 z.idx[:]+=13;z.confirm_idx[:]+=13
 return z
if __name__=='__main__':
 guard()
 e=pd.read_csv(P/'v78a/breakout_index.csv',usecols=['D'])
 stamps=np.unique(e.D.values[:,None]+np.arange(4)*300000)
 for tf in ['D1','H4','H1','M15','M5']:
  guard();T,raw,A=frame(tf);z=piv(raw,A)
  ids=np.unique(T.searchsorted(stamps,'right')-1)
  lv=[];bars=[]
  for n,j in enumerate(ids):
   if j<43:continue
   if n and n%4000==0:guard()
   levels,u=detect(raw,A,z,j)
   bars.append((T[j],A[j],raw[3][j],len(levels)))
   for h in levels:
    k=1 if h.kind=='support' else -1
    mask=(u.kind==-k)&(u.price>=h.low)&(u.price<=h.high)
    ix=np.flatnonzero(mask)
    lv.append((T[j],k,h.low,h.center,h.high,h.score,h.center in model.real[h.kind],h.meta['n_events'],h.meta['n_hold'],len(ix),T[u.idx[ix[-1]]] if len(ix) else -1,T[u.confirm_idx[ix[-1]]] if len(ix) else -1))
  pd.DataFrame(lv,columns='asof side lo center hi score peak events holds pivots last_pivot last_confirm'.split()).to_parquet(O/(tf+'_levels.parquet'),index=False)
  pd.DataFrame(bars,columns=['asof','atr','close','count']).to_parquet(O/(tf+'_bars.parquet'),index=False)
  ok=z.idx<z.confirm_idx
  pd.DataFrame({'formed':T[z.idx[ok]],'known':T[z.confirm_idx[ok]],'kind':z.kind[ok],'price':z.price[ok]}).to_parquet(O/(tf+'_pivots.parquet'),index=False)
  print(tf,len(bars),len(lv),flush=True)
 guard()
