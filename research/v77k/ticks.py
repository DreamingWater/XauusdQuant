from pathlib import Path
import sys
O=Path(__file__).resolve().parent
sys.path.insert(0,str(O.parent/'v77d12'))
sys.path.insert(0,str(O.parent/'v77g'))
from replay import *
from current_guard import guard
guard()
v=pd.read_csv(P/'v77/out.csv',parse_dates=['time'],low_memory=False).query("method=='V3'").copy()
assert v.year.between(2016,2025).all() and len(v)==11782
v['month']=v.time.dt.strftime('%Y-%m')
man=pd.read_csv(P/'R1_QA/train_2016_2025.csv');assert len(man)==120
for i,ref in enumerate(man.itertuples()):
 month=f'{2016+i//12}-{i%12+1:02}';dst=O/(month+'.csv')
 if dst.exists():continue
 guard();t,b,a=quotes(month,ref);rows=[]
 for r in v[v.month==month].itertuples():
  S=r.side;ms=r.time.value//1000000+1000
  j,k=t.searchsorted([ms,ms+3600000],'right')
  dist=(r.price-(b[j:k]+a[j:k])/2000)*S/r.atr
  lo=max(.3,np.floor(r.distance*2)/2);hi=min(6.,np.floor(r.distance*2)/2+.5)
  assert abs(r.price-S*r.distance*r.atr-r.level)<1e-6
  for seed,x in enumerate([r.distance,*np.random.default_rng(770000+r.Index).uniform(lo,hi,5)]):
   ids=np.flatnonzero(dist>=x-.2-1e-10)
   if not len(ids):continue
   l=j+ids[0];T=t[l];D=T+900000;w=t.searchsorted(D,'right')-1
   ok=D-t[w]<=5000 and np.diff(t[l:w+1]).max(initial=0)<=120000
   mid=(a[w]+b[w])/2000;spread=(a[w]-b[w])/1000
   for delay in ([1000,3000] if not seed else [1000]):
    u=t.searchsorted(D+delay,'right')
    for h in (15,30,60):
     e=t.searchsorted(D+delay+h*60000,'right')
     assert e<len(t)
     move=(b[e]+a[e]-b[u]-a[u])/2000
     cost=(a[e]-b[e]+a[u]-b[u])/2000
     rows.append([r.Index,r.year,r.time.hour,S,seed,x,r.atr,T,D,ok,mid,spread,delay,h,t[u],t[e],move,cost,mid*(.0003 if delay==1000 else .0005)])
 del t,b,a
 pd.DataFrame(rows,columns='uid year slot side seed distance scale touch decision ok mid spread delay h entry exit move half fee'.split()).to_csv(dst,index=False)
 if i%12==11:print(month,flush=True)
guard()
