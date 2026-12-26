from pathlib import Path
import sys,os,hashlib,msvcrt
import pandas as pd,numpy as np
import pyarrow as pa,pyarrow.parquet as pq
from numba import njit
R=Path(__file__).resolve().parent;P=R.parent
sys.path.insert(0,str(P/'factor_deep3'))
from guard import guard
NAMES=['full','time','trend','against','reduce','take','half']
SC={'main':(1000,3.),'spread':(1000,0.),'stress':(3000,5.)}
CASH=100000.;CAP=100.
@njit
def orders(t,b,a,D,s,A,delay,bp,mode):
 # columns: quote index, request ms, signed change in ounces (open positive), fill, fee, reason, reference, remaining qty, mean, cash flow, planned risk, fill risk
 j=np.searchsorted(t,D,'right')-1
 u=np.searchsorted(t,D+delay,'right');v=np.searchsorted(t,D+3600000+delay,'right')
 ref=(a[j]+b[j])/2000.
 fee=ref*bp/20000
 full=min(int(CAP/(A+2*fee)),int(400000/ref))
 assert full>=1 and v<len(t)
 x=np.zeros((6,12))
 first=(a[u] if s==1 else b[u])*.001
 stop=first-s*A
 units=0;avg=0.;peak=0.;n=0;stage=0;pending=1;due=u;request=D
 qty=full if mode in (0,4,5) else max(1,int(.5*full))
 init=qty
 anchor=ref;initial=qty*(A+2*fee);planned=initial
 for i in range(u,v+1):
  close=(b[i] if s==1 else a[i])*.001
  op=(a[i] if s==1 else b[i])*.001
  move=s*(close-first)/A
  if i>u and pending!=4:
   if i==v:
    pending=5;request=D+3600000;due=v;anchor=close
   elif move<=-1:
    pending=4;request=t[i];due=min(v,np.searchsorted(t,t[i]+delay,'right'));anchor=close
  if pending and i>=due:
   if pending>=4:qty=-units
   fill=op if qty>0 else close
   cash=-abs(qty)*fee
   if qty>0:
    avg=(avg*units+fill*qty)/(units+qty)
   else:cash+=(-qty)*s*(fill-avg)
   units+=qty
   risk=units*(s*(avg-stop)+2*fee)
   if qty!=0:
    x[n,0]=i;x[n,1]=request;x[n,2]=qty;x[n,3]=fill;x[n,4]=abs(qty)*fee;x[n,5]=pending
    x[n,6]=anchor;x[n,7]=units;x[n,8]=avg;x[n,9]=cash;x[n,10]=planned if qty>0 else 0.;x[n,11]=risk
    n+=1
   pending=0
   if units==0:break
  peak=max(peak,move)
  if pending or t[i]>=D+3600000:continue
  if move<=-1:
   pending=4;request=t[i];due=min(v,np.searchsorted(t,t[i]+delay,'right'));anchor=close
   continue
  if stage>=2 or mode==0 or mode==6:continue
  trigger=(mode==1 and t[i]>=D+300000*(stage+1)) or (mode==2 and move>=.35*(stage+1)) or (mode==3 and move<=-.35*(stage+1)) or (mode==4 and stage==0 and peak-move>=.5) or (mode==5 and move>=.5*(stage+1))
  if not trigger:continue
  stage+=1
  if mode<=3:
   anchor=op;unit=s*(op-stop)+2*fee
   left=CAP-units*(s*(avg-stop)+2*fee)
   if unit<=0 or left<=0:continue
   qty=min(int(min(25.,left)/unit),int(full*1.5)-units,int(400000/op)-units)
   if qty<=0:continue
   planned=CAP-left+qty*unit;pending=2
  else:
   qty=-(init//(2 if mode==4 else 3))
   if qty==0:continue
   anchor=close;pending=3
  request=t[i];due=np.searchsorted(t,t[i]+delay,'right')
 assert units==0
 return x[:n]
@njit
def mark(t,b,a,ev,start,peak):
 # Account net liquidation at each quote. Exposure includes reserved closing fees.
 bal=start;top=peak;dd=0.;loss=0.;margin=0.;minfree=start;low=start;high=start
 L=0.;S=0.;basis=0.;reserve=0.;k=0;hours=0.;ddcash=0.
 drawT=0;lossT=0;topT=0;lowT=0;highT=0
 for i in range(int(ev[0,0]),int(ev[-1,0])+1):
  if i>ev[0,0]:hours+=(L+S)*(t[i]-t[i-1])/3600000
  while True:
   fl=L*b[i]*.001-S*a[i]*.001-basis-reserve
   nav=bal+fl;mg=(L+S)*(a[i]+b[i])*.0005/20
   if nav>top:top=nav;topT=t[i]
   if nav>high:high=nav;highT=t[i]
   if nav<low:low=nav;lowT=t[i]
   if (top-nav)/top>dd:dd=(top-nav)/top;drawT=t[i]
   ddcash=max(ddcash,top-nav)
   if -fl>loss:loss=-fl;lossT=t[i]
   margin=max(margin,mg);minfree=min(minfree,nav-mg)
   if k==len(ev) or ev[k,0]!=i:break
   q=ev[k,2];s=ev[k,12]
   bal+=ev[k,9]
   if s>0:L+=q
   else:S+=q
   basis+=q*s*(ev[k,3] if q>0 else ev[k,8])
   reserve+=ev[k,4]*(1 if q>0 else -1)
   k+=1
 assert L==S==0 and abs(basis)<.00001 and abs(reserve)<.00001
 assert minfree>=0, 'insufficient free margin'
 return bal,top,dd,ddcash,loss,margin,minfree,low,high,hours,drawT,lossT,topT,lowT,highT

