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
 check();dst=R/("exit-"+month+".csv")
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
 paths=[]
 for r in d[d.time.str.startswith(month)].itertuples():
  check()
  D=int(r.decision);u,v=t.searchsorted([D+1000,D+3601000],'right')
  entrypx=a[u] if r.side>0 else b[u]
  px=b if r.side>0 else a
  x=(px[u:v+1]-entrypx)*r.side/(1000*r.atr)
  peak=np.maximum.accumulate(x)
  ts=t[u:v+1]
  ids=np.searchsorted(ts,D+np.arange(1,121)*30000,'right')-1
  paths.append([r.uid,r.h,*np.where(ids>=0,x[ids],np.nan)])
  def record(rule,j,reason):
   net=(px[j]-entrypx)*r.side*20000/(a[u]+b[u])-3
   if rule=='T60':assert abs(net-r.result)<1e-7
   rows.append([r.uid,r.h,rule,reason,t[u],t[j],entrypx/1000,px[j]/1000,net])
  for n in [15,30,60]:record('T'+str(n),t.searchsorted(D+n*60000+1000,'right'),'time')
  for name,sl,tp in [('stop',x<=-1,None),('target',None,x>=1.5),('pair',x<=-1,x>=1.5),('tight',x<=-.5,x>=1),('be',(peak>=1)&(x<=0),None),('trail',(peak>=1)&(peak-x>=.75),None)]:
   def first(mask):return mask.argmax() if mask is not None and mask.any() else len(x)
   l,g=first(sl),first(tp);k=min(l,g)
   if k>=len(x) or ts[k]>=D+3600000:record(name,v,'time')
   else:record(name,min(v,t.searchsorted(ts[k]+1000,'right')),'target' if g<l else name if name in ['be','trail'] else 'stop')
 pd.DataFrame(paths,columns=['uid','h']+list(range(1,121))).to_csv(R/('path-'+month+'.csv'),index=False,float_format='%.5f')
 tmp=dst.with_suffix('.part')
 pd.DataFrame(rows,columns='uid h rule reason entered exited entrypx exitpx net'.split()).to_csv(tmp,index=False)
 tmp.replace(dst)
 del raw,tab,t,b,a
 if m%12==11:print(month,flush=True);guard()
print('DONE')
