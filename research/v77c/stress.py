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
 check();dst=R/("stress-"+month+".csv")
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
  pre=max(t[i]-ms,np.diff(t[i:K+1]).max(initial=0))
  for h in [0,60,300]:
   D=t[K]+1000*h
   for delay in [0,1000,3000]:
    u,v=t.searchsorted([D+delay,D+3600000+delay],'right')
    assert v<len(t)
    scale=10000./(a[u]+b[u])
    mid=r.side*float(a[v]+b[v]-a[u]-b[u])*scale
    spread=float(a[u]-b[u]+a[v]-b[v])*scale
    rows.append([r.uid,h,delay,int(K==i),pre,t[u]-D,t[v]-D-3600000,mid,spread,mid-spread-3,-mid-spread-3])
 f=pd.DataFrame(rows,columns='uid h delay initial preGap fillMs closeMs mid spreadBp net3 reverse3'.split())
 tmp=dst.with_suffix('.part');f.to_csv(tmp,index=False);tmp.replace(dst)
 del raw,tab,t,b,a
 if m%12==11:print(month,flush=True);guard()
check()
p=pd.concat([pd.read_csv(R/('stress-%04d-%02d.csv'%(y,m))) for y in range(2016,2026) for m in range(1,13)],ignore_index=True).astype(float)
assert len(p)==2734*9 and not p.duplicated(['uid','h','delay']).any()
assert hashlib.sha256((R/'candidate.csv').read_bytes()).hexdigest()=='0e4102a45e7c5776e6d94028fff3344568b7d95655b9fb2cf6b00f345620141b'
d=pd.read_csv(R/'audit.csv')
q=p.merge(d,on=['uid','h'],validate='m:1')
base=q[q.delay==1000]
assert len(base)==4746 and np.allclose(base.net3,base.result)
print('initial/preGap120s/fill>5s',base.initial.sum()/3,(base.preGap>120000).sum()/3,(base.fillMs>5000).sum())
q['wide']=q.net3-.5*q.spreadBp
q['net0']=q.net3+3
q['net1']=q.net3+2
q['kind']=np.select([q.initial.eq(1),q.pos.lt(-.2)],['initial','jump'],'approach')
s=pd.concat([q.assign(group='all'),q[q.lrBuySell].assign(group='lr'),q[q.gbBuySell].assign(group='gb')])
for key in [[],['year'],['kind']]:
 a=s.groupby(['h','side','delay','group']+key).agg(n=('uid','size'),**{k:(k,'mean') for k in ['net3','reverse3','mid','spreadBp','net0','net1','wide','fillMs']})
 a.to_csv(R/('scenario'+''.join(key)+'.csv'),mode='x')
print('DONE')
