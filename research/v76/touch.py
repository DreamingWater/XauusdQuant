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
d=pd.read_csv(R/'edges.csv',parse_dates=['time'],low_memory=False)
assert len(d)==389 and d.usable.all()
rows=[];paths={}
for m,entry in enumerate(man.itertuples()):
 month=f'{2016+m//12}-{1+m%12:02d}'
 path=root/'ticks/development'/(month+'.parquet')
 assert path==Path(entry.file)
 if month not in set(d.time.dt.strftime('%Y-%m')):continue
 raw=path.read_bytes();assert hashlib.sha256(raw).hexdigest()==entry.sha256
 tab=pq.read_table(pa.BufferReader(raw),columns=['timestamp','bid','ask'],use_threads=False)
 t,b,a=[tab[k].to_numpy().astype('int64' if k=='timestamp' else 'int32',copy=False) for k in tab.column_names]
 if month=='2021-03':
  z=pd.read_parquet(root/'r3_run/recovered.parquet');assert len(z)==9
  t=np.r_[t,z.time];order=np.argsort(t,kind='stable');t=t[order];b=np.r_[b,z.bid][order];a=np.r_[a,z.ask][order]
 assert (np.diff(t)>=0).all() and (a>=b).all() and b.min()>0
 for r in d[(d.year==2016+m//12)&(d.time.dt.month==1+m%12)].itertuples():
  ms=r.time.value//1000000+1000;i,j=t.searchsorted([ms,ms+7200000],'right')
  price=(a[i] if r.edge>0 else b[i])/1000;mid=(a[i]+b[i])/2000
  opposite=(b if r.edge>0 else a)[i:j+1]/1000
  w=r.top-r.bottom;center=(r.top+r.bottom)/2
  pos=(opposite-center)*r.edge
  paths[str(r.time.value)]=opposite[t[i:j+1].searchsorted(ms+np.arange(241)*30000,'right')]
  for pad in [.1,.25,.5]:
   hit=np.flatnonzero((pos>=0)|(pos<=-(.5+pad)*w))
   for horizon in [15,30,60,120]:
    last=t.searchsorted(ms+horizon*60000,'right')-i
    k=hit[0] if len(hit) and hit[0]<last else last
    first=0 if k==last else 1 if pos[k]>=0 else -1
    fill=min(last,t.searchsorted(t[i+k]+1000,'right')-i)
    rows.append([r.time,r.year,r.edge,r.state,horizon,pad,first,r.edge*(opposite[fill]-price)*10000/mid-3,(t[i+fill]-t[i])/60000,np.diff(t[i:i+last+1]).max()/1000, (pos[:last+1]>=0).any()])
 del raw,tab,t,b,a
 if m%12==11:guard();print(month,len(rows))
s=pd.DataFrame(rows,columns='time year side state horizon pad first net duration gap ever'.split());assert len(s)==389*12
s.to_csv(R/'touch.csv',index=False);np.savez(R/'touch.npz',**paths)
print(s[s['pad']==.1].groupby('horizon').agg({'net':'mean','gap':'max','ever':'mean','first':lambda v:sum(v==1)}))
