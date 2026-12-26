from pathlib import Path
import pandas as pd,numpy as np,sys,hashlib,pyarrow as pa,pyarrow.parquet as pq
R=Path(__file__).resolve().parent;root=R.parent;sys.path.insert(0,str(root/'factor_deep3'))
from guard import guard
guard()
from datetime import datetime,timezone
import msvcrt
lock=open(R/'tick.lock','a+b');msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
def check():
 if datetime.now(timezone.utc)>=datetime(2026,12,19,21,30,tzinfo=timezone.utc):sys.exit()
check()
man=pd.read_csv(root/'R1_QA/train_2016_2025.csv');assert len(man)==120
d=pd.read_csv(root/'v77/out.csv',parse_dates=['time']);assert d.year.between(2016,2025).all()
d['uid']=d.index;d=d[d.method=="V3"]
for m,entry in enumerate(man.itertuples()):
 month=f'{2016+m//12}-{1+m%12:02d}'
 check();dst=R/("confirm-"+month+".csv")
 if dst.exists():continue
 rows=[]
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
  check()
  j=min(j,len(t)-1)
  q=(a[i:j+1]+b[i:j+1])/2000
  dist=(q-r.level)*r.side/r.atr
  ids=np.flatnonzero(dist<=.2)
  if not len(ids):continue
  k=ids[0];K=i+k
  if t[K]>ms+3600000:continue
  for h in (0,60,300):
   D=t[K]+1000*h
   J=t.searchsorted(D,'right')-1 if h else K
   s=dist[k:J-i+1]
   u,v=t.searchsorted([D+1000,D+3601000],'right')
   val=gap=np.nan
   if v<len(t):
    gap=max(np.diff(t[J:v+1]).max(),t[v]-D-3601000)/1000
    val=(b[v]-a[u] if r.side>0 else b[u]-a[v])*20000/(a[u]+b[u])-3
   rows.append([r.uid,h,D,s.min(),s.max(),s[-1],int(s.min()<=-.2 and s[-1]>=0),int(s.max()>=.5 and s[-1]<=.2 and s[-1]>=-.2),(a[J]-b[J])/1000,(D-t[J])/1000,gap,val])
 f=pd.DataFrame(rows,columns='uid h decision low high now reclaim retest cost stale gap result'.split())
 tmp=dst.with_suffix('.part');f.to_csv(tmp,index=False);tmp.replace(dst)
 del raw,tab,t,b,a
 if m%12==11:print(month,flush=True);guard()
print('DONE')
