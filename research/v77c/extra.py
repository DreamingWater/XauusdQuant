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
 check();dst=R/("extra-"+month+".csv")
 if dst.exists():continue
 rows=[]
 if not (set(pd.read_csv(R/('confirm-'+month+'.csv')).uid)-set(pd.read_csv(R/(month+'.csv')).uid)):
  continue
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
  if j<len(t) and t[j]-ms-7200000<=60000:continue
  j=min(j,len(t)-1)
  q=(a[i:j+1]+b[i:j+1])/2000
  dist=(q-r.level)*r.side/r.atr
  ids=np.flatnonzero(dist<=.2)
  if not len(ids):continue
  k=ids[0];K=i+k
  if t[K]>ms+3600000:continue
  u=t.searchsorted(t[K]+1000,'right');v=t.searchsorted(t[K]+3601000,'right')
  if v>=len(t):continue
  gross=(b[v]-a[u] if r.side>0 else b[u]-a[v])*20000/(a[u]+b[u])
  x=[r.uid,int(t[K]),dist[k],(t[K]-ms)/60000,(a[K]-b[K])/1000,np.diff(t[i:v+1]).max()/1000,gross-3]
  for seconds in [5,30,120,300]:
   left=t.searchsorted(t[K]-seconds*1000)
   z=(a[left:K+1]+b[left:K+1])/2000
   x.extend([len(z),r.side*(z[-1]-z[0])/r.atr,np.ptp(z)/r.atr])
  rows.append(x)
 f=pd.DataFrame(rows,columns='uid stamp pos wait spread maxGap net60'.split()+[k+str(h) for h in [5,30,120,300] for k in ['ticks','move','range']])
 tmp=dst.with_suffix('.part');f.to_csv(tmp,index=False);tmp.replace(dst)
 del raw,tab,t,b,a
 if m%12==11:print(month,flush=True);guard()
print('DONE')


