from pathlib import Path
import sys
O=Path(__file__).resolve().parent
sys.path.insert(0,str(O.parent/'v77d12'))
sys.path.insert(0,str(O.parent/'v77g'))
from replay import *
from current_guard import guard
guard()
m=pd.read_parquet(P/'bars_checked/train_2016_2025/M5.parquet')
m=m[m.full_minutes&m.in_23h_window&~m.ambiguous_close&~m.ambiguous_open].set_index('available_utc')
assert m.index.year.min()==2016 and m.index.year.max()==2025 and m.index.is_unique
f=pd.DataFrame({k:(m['bid_'+k]+m['ask_'+k])/2 for k in ['open','high','low','close']})
c=f.close;day=f.index.floor('D')
f['atr']=pd.concat([f.high-f.low,(f.high-c.shift()).abs(),(f.low-c.shift()).abs()],axis=1).max(axis=1).rolling(14).mean()
f=f[(f.index.minute==0)&(f.index.hour>=1)&(f.index.hour<=20)&(f.atr>0)&f.index.to_series().diff(13).eq(pd.Timedelta(minutes=65))]
@njit
def scan(t,b,a,start,A):
 out=[]
 for w in (10,30,60,180,300,0):
  W=max(w,60 if w==0 else w)*1000
  j=np.searchsorted(t,start,'right')
  if w==0:j=np.searchsorted(t,start+900000,'right')
  end=np.searchsorted(t,start+1800000,'right')
  p=np.searchsorted(t,start-W,'right')-1
  if p<0:continue
  for i in range(j,end):
   if t[i]==t[i+1]:continue
   D=t[i]
   while t[p+1]<=D-W:p+=1
   if D-W-t[p]>5000:continue
   mid=(a[i]+b[i])*.0005
   drop=(a[p]+b[p])*.0005-mid
   if w>0 and drop<1.5*A*np.sqrt(w/300.):continue
   z=np.searchsorted(t,D-W//4,'right')-1
   if D-W//4-t[z]>5000:continue
   tail=(a[z]+b[z])*.0005-mid
   mu=0.;ok=True
   for k in range(15):
    stamp=D-W-k*60000
    q=np.searchsorted(t,stamp,'right')-1
    if q<0 or stamp-t[q]>15000:ok=False;break
    mu+=(a[q]+b[q])*.0005/15
   if not ok:continue
   half=full=mean=-1.
   peak=-1e6;low=1e6
   for k in range(i+1,np.searchsorted(t,D+3600000,'right')):
    val=(a[k]+b[k])*.0005-mid
    sec=(t[k]-D)/1000
    if w>0 and half<0 and val>=drop*.5:half=sec
    if w>0 and full<0 and val>=drop:full=sec
    if mean<0 and mu>mid and val>=mu-mid:mean=sec
    if sec<=1800:peak=max(peak,val);low=min(low,val)
   for delay in (1000,3000):
    u=np.searchsorted(t,D+delay,'right')
    for n in (5,15,30,60,0):
     E=D+n*60000
     if n==0:
      E=D+1800000
      if mean>=0:E=min(E,D+int(round(mean*1000)))
     v=np.searchsorted(t,max(t[u],E)+delay,'right')
     fee=mid*(.0003 if delay==1000 else .0005)
     out.append((w,D,A,mid,drop,tail,mu,(a[i]-b[i])*.001,half,full,mean,peak,low,delay,n,t[u],t[v],a[u]*.001,b[v]*.001,(a[v]+b[v]-a[u]-b[u])*.0005,fee,(b[v]-a[u])*.001-fee,max(t[u]-D,t[v]-max(t[u],E))-delay))
   break
 return out
man=pd.read_csv(P/'R1_QA/train_2016_2025.csv');assert len(man)==120
for i,ref in enumerate(man.itertuples()):
 month=f'{2016+i//12}-{i%12+1:02}';dst=O/(month+'.parquet')
 if dst.exists():continue
 guard();t,b,a=quotes(month,ref);rows=[]
 for r in f[(f.index.year==2016+i//12)&(f.index.month==i%12+1)].itertuples():
  ms=r.Index.value//1000000
  if t[-1]>ms+5410000 and t[0]<ms-1200000:rows.extend(scan(t,b,a,ms,r.atr))
 d=pd.DataFrame(rows,columns='w D atr mid drop tail mu spread half full meansec peak low delay n entry exit price close gross fee net lag'.split())
 assert d.lag.min()>=0
 d.loc[d.peak==-1e6,['peak','low']]=np.nan
 d.to_parquet(dst,index=False)
 del t,b,a
 if i%12==11:print(month,len(d),flush=True)
guard()

