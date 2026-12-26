from pathlib import Path
import pandas as pd,numpy as np,sys,hashlib,pyarrow as pa,pyarrow.parquet as pq
R=Path(__file__).resolve().parent;root=R.parent;sys.path.insert(0,str(root/'factor_deep3'))
from guard import guard
guard()
src=root/'v69/signals.csv';assert hashlib.sha256(src.read_bytes()).hexdigest()=='0ea6e2bf2a389d618de5e1b6664128b231127b4214a8fd0dc88031c14a0b9fa6'
d=pd.read_csv(src,parse_dates=['time']);d['focus']=(d.year>=2021)&(d.pn120>0)
assert len(d)==12395 and d.focus.sum()==188 and d.year.max()==2025
x=pd.read_parquet(root/'bars_checked/train_2016_2025/M15.parquet').set_index('available_utc')
h,l,c=[(x['bid_'+k]+x['ask_'+k])/2 for k in ['high','low','close']]
d['atr']=(np.maximum(h,c.shift())-np.minimum(l,c.shift())).rolling(14).mean().reindex(d.time).values
man=pd.read_csv(root/'R1_QA/train_2016_2025.csv');assert len(man)==120
rows=[];paths={}
for m,entry in enumerate(man.itertuples()):
 month=f'{2016+m//12}-{1+m%12:02d}'
 path=root/'ticks/development'/(month+'.parquet')
 assert path==Path(entry.file)
 raw=path.read_bytes();assert hashlib.sha256(raw).hexdigest()==entry.sha256
 tab=pq.read_table(pa.BufferReader(raw),columns=['timestamp','bid','ask'],use_threads=False)
 t,b,a=[tab[k].to_numpy().astype('int64' if k=='timestamp' else 'int32',copy=False) for k in tab.column_names]
 if month=='2021-03':
  z=pd.read_parquet(root/'r3_run/recovered.parquet');assert len(z)==9
  t=np.r_[t,z.time];order=np.argsort(t,kind='stable');t=t[order];b=np.r_[b,z.bid][order];a=np.r_[a,z.ask][order]
 assert (np.diff(t)>=0).all() and (a>=b).all() and b.min()>0
 for r in d[(d.year==2016+m//12)&(d.time.dt.month==1+m%12)].itertuples():
  ms=r.time.value//1000000+1000;i,j=t.searchsorted([ms,ms+7200000],'right')
  if j>=len(t) or t[i]-ms>60000 or t[j]-ms-7200000>60000:continue
  ts=t[i:j+1];mid=(float(a[i])+b[i])/2
  quote=(b if r.side==1 else a)[i:j+1].astype(float)
  y=(quote-(a[i] if r.side==1 else b[i]))*r.side*10000/mid-3
  assert abs(y[-1]-r.n120)<1e-6
  if np.diff(ts).max()>120000:continue
  last=len(y)-1;u=max(10,1.5*r.atr*1e7/mid)
  edge=({5:r.hi,6:r.lo,7:r.lo,8:r.hi}).get(r.event,r.low if r.side==1 else r.high)
  peak=np.maximum.accumulate(y);q=ts.searchsorted(ms+1800000,'right')
  z=dict(id=r.id,R=u,mfe=y.max(),mae=y.min(),pre=np.min(y[:y.argmax()+1]),peakMin=(ts[y.argmax()]-ts[0])/60000,base=y[-1])
  if r.focus:paths[str(r.id)]=y[ts.searchsorted(ms+np.arange(121)*60000,'right')]
  def fill(k):
   if k>=last:return last
   j0=ts.searchsorted(ts[k]+1000,'right');j0=min(last,j0)
   return j0 if ts[j0]-ts[k]<=61000 else -1
  def first(cond):return int(cond.argmax()) if cond.any() else last
  for key,k in [('fixed',first(abs(y)>=20)),('wide',first((y>=40)|(y<=-20))),('atr',first((y>=2*u)|(y<=-u))),('structure',first(r.side*(quote-edge*1000)<=-250*r.atr)),('trail',first((y<=-u)|((peak>=u)&(y<=peak-u)))),('protect',first((y<=-u)|(y>=2*u)|((peak>=u)&(y<=0)))),('clock',q if y[q]<=0 else last),('half',first(abs(y)>=u))]:
   v=fill(k);p=y[v] if v>=0 else np.nan
   if key=='half' and k<last and y[k]>=u and v>=0:
    jj=fill(min(last,v+first(y[v:]<=0)));p=(p+y[jj])/2 if jj>=0 else np.nan;v=jj
   z[key]=p;z[key+'Min']=(ts[v]-ts[0])/60000 if v>=0 else np.nan
  rows.append(z)
 del raw,tab,t,b,a
 if m%24==23:print(month,len(rows),flush=True);guard()
out=d.merge(pd.DataFrame(rows),how='left',on='id');out.to_csv(R/'results.csv',index=False);np.savez(R/'paths.npz',**paths)
print(out[out.focus].groupby('event').base.agg(['size','count','mean']))
