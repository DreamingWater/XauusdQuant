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
  for delay in [1000,3000]:
   u=t.searchsorted(D+delay,'right')
   price=(a[u] if s==1 else b[u])/1000
   if delay==1000:assert t[u]==r.entry and abs(price-r.entryPrice)<1e-6 and abs(fee-r.fee/r.oz)<1e-6
   for h in [15,30,60]:
    v=t.searchsorted(D+h*60000+delay,'right')
    z=s*((b if s==1 else a)[u:v+1]/1000-price)
    k=np.flatnonzero(abs(z)>=.5*r.atr)
    cost=fee*delay**0 if delay==1000 else fee*5/3
    gross=z[-1];net=gross-cost
    if h==60 and delay==1000 and r.reason==5:assert abs(net-r.net/r.oz)<1e-6
    out.append([r.uid,h,delay,t[u],t[v],price,price+s*gross,max(0,z.max()),max(0,-z.min()),gross,cost,net,int(np.sign(z[k[0]])) if len(k) else 0,t[u+z.argmax()],t[u+z.argmin()],np.diff(t[j:v+1]).max(),t[v]-D-h*60000])
 del t,b,a
 pd.DataFrame(out,columns='uid h delay enter leave price close mfe mae gross cost pnl first peak trough gap lag'.split()).to_csv(path,index=False)
 if i%12==11:print(month,flush=True)
guard()
