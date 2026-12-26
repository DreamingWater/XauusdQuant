from pathlib import Path
import sys
O=Path(__file__).resolve().parent
sys.path.insert(0,str(O.parent/'v77d12'))
sys.path.insert(0,str(O.parent/'v77g'))
from replay import *
from current_guard import guard
guard()
q=pd.read_csv(P/'v77h/features.csv')
assert len(q)==2734 and q.year.between(2016,2025).all()
man=pd.read_csv(P/'R1_QA/train_2016_2025.csv');assert len(man)==120
for i,ref in enumerate(man.itertuples()):
 month=f'{2016+i//12}-{i%12+1:02}'
 path=O/(month+'.csv')
 if path.exists():continue
 guard();t,b,a=quotes(month,ref);out=[]
 for r in q[q.day.str.startswith(month)].itertuples():
  D=int(r.decision);s=r.side
  j=t.searchsorted(D,'right')-1
  fee=(a[j]+b[j])/2000*.0003
  refmid=(a[j]+b[j])/2000;sp=(a[j]-b[j])/1000
  for lag in [1000,3000]:
   u=t.searchsorted(D+lag,'right');price=(a[u] if s==1 else b[u])/1000
   for h in [15,30,60]:
    v=t.searchsorted(D+h*60000+lag,'right')
    z=s*((b if s==1 else a)[u:v+1]/1000-price)
    move=(a[u:v+1]+b[u:v+1]-a[u]-b[u])/2000
    first=np.flatnonzero(abs(move)>=.15*r.atr)
    direct=np.sign(move[first[0]]) if len(first) else 0
    hit=np.flatnonzero((z>=r.atr)|(z<=-.5*r.atr))
    trigger=int(t[u+hit[0]]) if len(hit) else 0
    ix=min(v,t.searchsorted(trigger+lag,'right')) if trigger else v
    reason=np.sign(z[hit[0]]) if len(hit) else 0
    fee0=fee*(1 if lag==1000 else 5/3)
    out.append([r.uid,h,lag,refmid,sp,t[u],price,direct,reason,trigger,t[ix],z[ix-u]-fee0,z[-1]-fee0,z.max(),z.min(),max(0,z[:ix-u+1].max()),max(0,-z[:ix-u+1].min())])
 del t,b,a
 pd.DataFrame(out,columns='uid h delay mid spread entry openPx direct barrier trigger end bracket timed high low bFav bBad'.split()).to_csv(path,index=False)
 if i%12==11:print(month,flush=True)
guard()
