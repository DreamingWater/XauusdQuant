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
d=pd.read_csv(root/'v72/all.csv',parse_dates=['time']);d=d[d.status.isin(['test','history'])];assert len(d)==12372 and d.year.max()==2025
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
  ts=t[i:j+1];mid=(a[i:j+1]+b[i:j+1])*.5
  assert np.diff(ts).max()<=120000
  cut=ts.searchsorted(ms+899000)
  edge=(r.hi if r.side>0 else r.lo)*1000
  dist=(mid[:cut]-edge)*r.side
  buf=r.atr_x*200
  near=np.flatnonzero(dist<=buf)
  typ='other' if r.event<5 else 'failed' if dist[-1]<-buf else 'reclaim' if len(near) and dist[-1]>buf else 'held' if not len(near) else 'test'
  if r.focus:paths[str(r.id)]=mid[ts.searchsorted(ms+np.arange(241)*30000,'right')]/1000
  for delay in [0,15]:
   l=0 if not delay else ts.searchsorted(ms+900000,'right')
   diff=mid[l:]-mid[l];ab=abs(diff);end=j-i
   for key,D in [('D3',3000),('D5',5000),('D10',10000),('A1',1000*r.atr_x),('A15',1500*r.atr_x)]:
    assert D>0
    hit=np.flatnonzero(ab>=D)
    k=l+hit[0] if len(hit) else end
    side=int(np.sign(mid[k]-mid[l])) if len(hit) else 0
    tie=bool(len(hit) and np.any((ts[l:]==ts[k])&(diff*side<=-D)))
    v=min(end,ts.searchsorted(ts[k]+1000,'right'))
    L=(float(b[i+v])-a[i+l])*1e4/mid[l]-3;S=(float(b[i+l])-a[i+v])*1e4/mid[l]-3
    gross=(mid[v]-mid[l])*1e4/mid[l]
    rows.append([r.id,delay,key,D/1000,mid[l]/1000,side,(ts[k]-ts[l])/60000,(ts[v]-ts[k])/1000,mid[k]/1000,mid[v]/1000,L,S,gross,ab.max(),diff.max()>=D and diff.min()<=-D,tie,typ if delay else 'initial',dist.min()/buf if delay else 0,dist[-1]/buf if delay else 0])
 del raw,tab,t,b,a
 if month.endswith('12'):print(month,len(rows));guard()
pd.DataFrame(rows,columns='id delay band D entry first minute lag trigger fill long short gross maxabs both tie shape minEdge lastEdge'.split()).to_csv(R/'tick.csv',index=False)
np.savez(R/'paths.npz',**paths)
