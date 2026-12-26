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
  atr=r.atr
  until=t.searchsorted(ms+5400000,'right')
  p=(a[j:until]+b[j:until])/2000
  z=(p-r.level)*S/atr
  def first(start,mask,stop):
   if start is None:return None
   ix=np.flatnonzero(mask[start:stop])
   return start+ix[0] if len(ix) else None
  approach=first(0,z<=.45,k-j)
  touch=first(0,z<=.2+1e-10,k-j)
  stages={}
  if approach is not None:stages['near']=int(t[j+approach])
  if touch is not None:
   T=int(t[j+touch]);stop=t.searchsorted(T+1800000,'right')-j
   stages.update(touch=T,wait5=T+300000,wait15=T+900000)
   breach=first(touch,z<=-.15,stop)
   ret=first(breach,z>=.05,stop)
   bounce=first(touch,z>=.30,stop)
   test=first(bounce,z<=.10,stop)
   second=first(test,z>=.25,stop)
   for name,pos in [('reject',bounce),('false',ret),('retest',second)]:
    if pos is not None:stages[name]=int(t[j+pos])
  for stage,D in stages.items():
   w=t.searchsorted(D,'right')-1;mid=(a[w]+b[w])/2000
   ix=t.searchsorted(D-np.array([1800000,900000,300000]),'right')-1
   if ix.min()<0:continue
   past=(a[ix]+b[ix])/2000
   far,pre,recent=(mid-past)*S/atr
   path=((a[ix[1]:w+1]+b[ix[1]:w+1])/2000-mid)*S/atr
   recovery=-path.min();give=path.max()
   gap=np.diff(t[ix[0]:w+1]).max(initial=0)
   for delay in [1000,3000]:
    u,e=t.searchsorted([D+delay,D+1800000+delay],'right')
    assert e<len(t)
    entry=(a[u] if S==1 else b[u])/1000
    close=(b[e] if S==1 else a[e])/1000
    gross=S*(a[e]+b[e]-a[u]-b[u])/2000
    cost=(a[u]-b[u]+a[e]-b[e])/2000
    fee=mid*(.0003 if delay==1000 else .0005)
    assert abs(S*(close-entry)-gross+cost)<1e-7
    y=S*((b if S==1 else a)[u:e+1]/1000-entry)
    rows.append([r.Index,r.year,r.time.hour,S,stage,D,r.level,atr,mid,far,pre,recent,recovery,give,gap,D-t[w],delay,t[u],t[e],entry,close,gross,cost,fee,gross-cost-fee,max(0,y.max()),max(0,-y.min())])
 del t,b,a
 pd.DataFrame(rows,columns='uid year slot side stage D level atr mid far pre recent recovery give gap stale delay entry exit price close gross spread fee net mfe mae'.split()).to_csv(dst,index=False)
 if i%12==11:print(month,flush=True)
guard()
