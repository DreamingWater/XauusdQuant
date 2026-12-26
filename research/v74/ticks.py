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
   k=hit[0];s=int(np.sign(move[k]));u=s*move
   assert not ((ts==ts[k])&(u<=-D)).any()
   p=ts.searchsorted(ts[k]+60000,'right')-1;q=ts.searchsorted(ts[k]+120000,'right')-1
   def trade(t0):
    v=ts.searchsorted(t0+1000,'right')
    if ts[v]-t0>61000:return [np.nan]*6
    gross=(mid[-1]-mid[v])*s*1e4/mid[v]
    cost=((a[i+v]-b[i+v])+(a[j]-b[j]))*5000/mid[v]+3
    return [(ts[v]-ms)/60000,mid[v]/1000,gross,cost,gross-cost,(ts[v]-t0)/1000]
   v1=(u[p]-u[k])/D;v2=(u[q]-u[p])/D
   rows.append([r.id,band,D/1000,mid[0]/1000,(ts[k]-ms)/60000,s,mid[k]/1000,r.squeeze,k,u[k]/D,-u[:k+1].min()/D,(a[i+k]-b[i+k])/D,(u[k]-u[max(0,k-20)])/D,
    u.min()<=-D,u[k:].min()<=0,u[k:].max()>=2*D,v1,v2,
    bool(u[q]>=D and u[k:q+1].min()>0),bool(v2>max(0,v1) and u[q]>=1.25*D and u[k:q+1].min()>0),
    *trade(ts[k]),*trade(ts[k]+120000)])
 del raw,tab,t,b,a
 if month.endswith('12'):print(month,len(rows));guard()
cols='id band D ref minute direction trigger squeeze ticks overshoot adverse width impulse sweep back extend leg1 leg2 hold accel entryMin entry gross cost net lag lateMin late lateGross lateCost lateNet lateLag'.split()
f=pd.DataFrame(rows,columns=cols);print(f.isna().sum().sum())
f.to_csv(R/'events.csv',index=False);np.savez(R/'paths.npz',**paths)
