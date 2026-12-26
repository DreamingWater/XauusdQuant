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
assert hashlib.sha256((R/'candidate.csv').read_bytes()).hexdigest()=='0e4102a45e7c5776e6d94028fff3344568b7d95655b9fb2cf6b00f345620141b'
d=pd.read_csv(R/'audit.csv')
assert len(d)==4746 and d.year.between(2021,2025).all()
for m,entry in enumerate(man.itertuples()):
 if m<60:continue
 month=f'{2016+m//12}-{1+m%12:02d}'
 check();dst=R/("verify-"+month+".csv")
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
 from bisect import bisect_right
 trades=pd.read_csv(R/('exit-'+month+'.csv')).set_index(['uid','h','rule'])
 for r in d[d.time.str.startswith(month)].itertuples():
  check()
  D=int(r.decision); start=pd.Timestamp(r.time).value//1000000+1000
  begin=bisect_right(t,start)
  K=next(k for k in range(begin,bisect_right(t,start+3600000)) if ((a[k]+b[k])/2000-r.level)*r.side/r.atr<=.2)
  assert t[K]==r.stamp and t[K]+1000*r.h==D
  buy=r.side==1
  openq,closeq=(a,b) if buy else (b,a)
  u=bisect_right(t,D+1000)
  j=bisect_right(t,D+3601000)
  force={'T15':bisect_right(t,D+901000),'T30':bisect_right(t,D+1801000),'T60':j}
  high=-np.inf
  for i in range(u,bisect_right(t,D+3599999)):
   f=(float(closeq[i])-openq[u])*r.side/(r.atr*1000)
   high=max(high,f)
   for key,hit in (('stop',f<=-1),('target',f>=1.5),('pair',f<=-1 or f>=1.5),('tight',f<=-.5 or f>=1),('be',high>=1 and f<=0),('trail',high>=1 and high-f>=.75)):
    if hit and key not in force:force[key]=bisect_right(t,t[i]+1000)
   if len(force)==9:break
  for name in ['T15','T30','T60','stop','target','pair','tight','be','trail']:
   row=trades.loc[(r.uid,r.h,name)]
   w=force.get(name,j)
   assert row.entered==t[u] and row.exited==t[w] and row.exitpx==closeq[w]/1000
   assert abs(row.net-((closeq[w]-openq[u])*r.side*20000/(b[u]+a[u])-3))<1e-7
  rows.append([r.uid,r.h,9])
 pd.DataFrame(rows,columns=['uid','h','checked']).to_csv(dst,index=False,mode='x')
 del raw,tab,t,b,a
 if m%12==11:print(month,flush=True);guard()
print('DONE')
