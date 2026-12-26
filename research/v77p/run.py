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
for n in [12,48]:
 f['H'+str(n)]=f.high.rolling(n).max();f['L'+str(n)]=f.low.rolling(n).min()
f['Hd']=f.high.groupby(day).cummax();f['Ld']=f.low.groupby(day).cummin()
f['cont']=f.index.to_series().diff(11).eq(pd.Timedelta(minutes=55))
f['cont4']=f.index.to_series().diff(47).eq(pd.Timedelta(minutes=235))
f['drift']=(c-f.open.shift(11)).abs()/(f.H12-f.L12)
f['cross']=c.rolling(12).apply(lambda x:0,raw=True) if False else 0
arr=np.lib.stride_tricks.sliding_window_view(c.values,12)>(.5*(f.H12+f.L12)).values[11:,None]
f.iloc[11:,f.columns.get_loc('cross')]=(arr[:,:-1]!=arr[:,1:]).sum(1)
f=f[(f.index.minute==0)&(f.index.hour>=1)&(f.index.hour<=20)&f.cont&(f.atr>0)]
events=pd.read_csv(P/'v77n/events.csv').query("kind=='hour' and side==1 and breach>0")
@njit
def outcomes(t,b,a,D,A,delay,bp):
 i=np.searchsorted(t,D,'right')-1
 u=np.searchsorted(t,D+delay,'right')
 price=a[u]/1000
 fee=(a[i]+b[i])*.0005*bp/10000
 vals=[]
 for n in (15,30,60,120,0):
  E=D+60000*(n if n else 60)
  if not n:
   peak=price
   for k in range(u,np.searchsorted(t,E)):
    p=b[k]/1000
    peak=max(peak,p)
    if p<=price-A or (peak>=price+A and p<=peak-.5*A):
     E=t[k];break
  v=np.searchsorted(t,E+delay,'right')
  vals.append((n,t[u],t[v],price,b[v]/1000,(a[v]+b[v]-a[u]-b[u])*.0005,fee,b[v]/1000-price-fee,max(t[u]-D,t[v]-E)-delay))
 return vals
man=pd.read_csv(P/'R1_QA/train_2016_2025.csv');assert len(man)==120
for i,ref in enumerate(man.itertuples()):
 month=f'{2016+i//12}-{i%12+1:02}';dst=O/(month+'.csv')
 if dst.exists():continue
 guard();t,b,a=quotes(month,ref);rows=[];pre=[]
 def signal(ms,D,A,kind,secs,L):
  if D+7210000>=t[-1]:return
  ix=t.searchsorted(D-np.arange(0,301,5)*1000,'right')-1
  if ix[-1]<0:return
  p=(a[ix]+b[ix])*.0005
  drop=(p[12]-p[0])/A
  slow=(p[3]-p[0])<(p[12]-p[3])/3
  vol=np.abs(np.diff(p[:13])).sum()
  key=len(pre)
  pre.append([ms,D,A,kind,secs,L,drop,(p[-1]-p[0])/A,slow,drop*A/max(vol,.00001),(a[ix[0]]-b[ix[0]])/1000,D-t[ix[-1]]<=310000 and np.diff(t[ix[-1]:ix[0]+1]).max(initial=0)<=60000])
  for delay,bp in [(1000,3),(3000,5)]:
   for val in outcomes(t,b,a,D,A,delay,bp):rows.append([key,delay,*val])
 for h in events[events.day.str.startswith(month)].itertuples():
  signal(h.snap,h.breach,h.atr,'random' if h.rand else 'real',(h.breach-h.touch)/1000,h.level)
 for r in f[(f.index.year==2016+i//12)&(f.index.month==i%12+1)].itertuples():
  ms=r.Index.value//1000000
  ds=ms+np.arange(1,31)*60000
  ix=t.searchsorted(np.r_[ms,ds],'right')-1
  if ix[0]<0:continue
  prices=(a[ix]+b[ix])*.0005
  ok=(-np.diff(prices)>=.25*r.atr)&(ds-t[ix[1:]]<=5000)&(ds-60000-t[ix[:-1]]<=5000)
  if ok.any():signal(ms,ds[ok.argmax()],r.atr,'ordinary',-1,np.nan)
 pd.DataFrame(pre,columns='snap D atr kind secs level drop drop5 slow efficiency spread ok'.split()).to_csv(O/('p'+month+'.csv'),index=False)
 pd.DataFrame(rows,columns='id delay n entry exit price close gross fee net lag'.split()).to_csv(dst,index=False)
 del t,b,a
 if i%12==11:print(month,flush=True)
guard()
