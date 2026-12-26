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
m5=pd.read_parquet(root/'bars_checked/train_2016_2025/M5.parquet').set_index('available_utc')
cl=(m5.bid_close+m5.ask_close)/2
w=cl.rolling(20).std()/cl.rolling(20).mean()
d['squeeze']=w.rolling(288).rank(pct=True).reindex(d.time).values
assert d['squeeze'].notna().all()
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
  move=mid-mid[0];ab=abs(move)
  if r.focus:paths[str(r.id)]=mid[ts.searchsorted(ms+np.arange(241)*30000,'right')]/1000
  for band,D in [('D3',3000),('D5',5000),('A05',500*r.atr_x),('A1',1000*r.atr_x)]:
   hit=np.flatnonzero(ab>=D)
   if not len(hit) or ts[hit[0]]>ms+1800000:continue
   k=hit[0];s=int(np.sign(move[k]));u=s*move;K=k+i;T=t[K]
   z=dict(id=r.id,band=band,stamp=T)
   for sec in [5,30,60,300]:
    left=t.searchsorted(T-sec*1000)
    m0=(a[left:K+1]+b[left:K+1])*.5
    delta=s*np.diff(m0)/D
    sp=(a[left:K+1]-b[left:K+1])/D
    near=(s*(m0-mid[0])>.9*D)
    h=dict(n=len(m0),travel=delta.sum(),eff=delta.sum()/(abs(delta).sum()+1e-8),rv=np.linalg.norm(delta),flow=np.sign(delta).mean() if len(delta) else 0,tests=(near[1:]&~near[:-1]).sum(),inside=near.mean(),spread=sp.mean(),spike=sp[-1]/max(1e-9,sp.mean()),jump=delta[-1] if len(delta) else 0,gap=t[K]-t[K-1])
    z.update({'f'+str(sec)+'_'+key:v for key,v in h.items()})
   for sec in [30,60,120,300]:
    p,q=ts.searchsorted([T+sec*500,T+sec*1000],'right')-1
    z['y'+str(sec)]=int(u[q]-u[p]>max(0,u[p]-u[k]) and u[q]>=1.25*D and u[k:q+1].min()>0)
    f=ts.searchsorted(T+sec*1000+1000,'right')+i
    l=t.searchsorted(T+1000,'right')
    z['short'+str(sec)]=((b[f]-a[l]) if s>0 else (b[l]-a[f]))*20000/(a[l]+b[l])-3
   for lag in [0,100,300,1000,2000]:
    l,f=t.searchsorted([T+lag,ms-1000+7200000+lag],'right')
    px=(a[l]+b[l])/2
    z['net'+str(lag)]=((b[f]-a[l]) if s>0 else (b[l]-a[f]))*10000/px
    z['delay'+str(lag)]=t[l]-T
    z['slip'+str(lag)]=s*((a if s>0 else b)[l]-(a if s>0 else b)[K])*10000/px
    if lag==1000:
     z.update(inUSD=(a[l]-b[l])/1000,outUSD=(a[f]-b[f])/1000,spreadBP=(a[l]-b[l]+a[f]-b[f])*5000/px)
   if band=='D5' or r.focus:
    ix=t.searchsorted(T+np.arange(-60,301)*1000,'right')-1
    paths[str(r.id)+band]=(a[ix]+b[ix])/2000
   rows.append(z)
 del raw,tab,t,b,a
 if month.endswith('12'):print(month,len(rows));guard()
f=pd.DataFrame(rows);print(f.isna().sum().sum())
f.to_parquet(R/'tick.parquet',index=False);np.savez_compressed(R/'paths.npz',**paths)
