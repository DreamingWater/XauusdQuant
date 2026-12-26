from pathlib import Path
import sys
O=Path(__file__).resolve().parent
sys.path.insert(0,str(O.parent/'v77d12'))
sys.path.insert(0,str(O.parent/'v77g'))
from replay import *
from current_guard import guard
guard()
q=pd.read_csv(P/'v77k/signals.csv').query('delay==1000 and cheap and risk and year>=2021')
man=pd.read_csv(P/'R1_QA/train_2016_2025.csv');assert len(man)==120
for i,ref in enumerate(man.itertuples()):
 month=f'{2016+i//12}-{i%12+1:02}'
 g=q[q.day.str.startswith(month)]
 if not len(g):continue
 dst=O/(month+'.csv')
 if dst.exists():continue
 guard();t,b,a=quotes(month,ref);rows=[]
 for r in g.itertuples():
  for delay in [0,250,500,1000,2000,3000,5000]:
   u,v=t.searchsorted([r.decision+delay,r.decision+60000*r.h+delay],'right')
   assert v<len(t)
   price=(a[u] if r.side==1 else b[u])*.001
   close=(b[v] if r.side==1 else a[v])*.001
   result=r.side*(close-price)
   if delay==1000:assert abs(result-r.gross+r.half)<1e-6 and t[u]==r.entry and t[v]==r.exit
   rows.append([r.uid,r.h,delay,t[u],t[v],price,close,result,(a[u]-b[u])/1000,(a[v]-b[v])/1000])
 del t,b,a
 pd.DataFrame(rows,columns='uid h delay enter leave price close paid sp1 sp2'.split()).to_csv(dst,index=False)
 if i%12==11:print(month,flush=True)
guard()
