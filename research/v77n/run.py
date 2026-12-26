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
@njit
def event(t,b,a,j,k,L,S,A):
 T=-1;breach=-1;back=-1;depth=0.;second=0;outside=0;prev=False
 for i in range(j,k):
  x=((a[i]+b[i])*.0005-L)*S/A
  if x<=.1:T=i;break
 if T<0:return -1,0,0,0.,0,0,0
 end=np.searchsorted(t,t[T]+900000,'right')
 for i in range(T,end):
  x=((a[i]+b[i])*.0005-L)*S/A
  if x<=-.15 and breach<0:breach=i
  if breach>=0 and back<0:
   depth=max(depth,-x)
   if x>=.05:back=i
  elif back>=0 and x<=-.15:second=1
  if x<0:outside+=1
 return T,breach,back,depth,second,outside,end
man=pd.read_csv(P/'R1_QA/train_2016_2025.csv');assert len(man)==120
for i,ref in enumerate(man.itertuples()):
 month=f'{2016+i//12}-{i%12+1:02}';dst=O/(month+'.csv')
 if dst.exists():continue
 guard();t,b,a=quotes(month,ref);rows=[]
 for r in f[(f.index.year==2016+i//12)&(f.index.month==i%12+1)].itertuples():
  ms=r.Index.value//1000000
  j,k=t.searchsorted([ms,ms+1800000],'right')
  if k==j or t[-1]<=ms+4600000:continue
  for S in [1,-1]:
   L=r.L12 if S==1 else r.H12;F=r.L48 if S==1 else r.H48;U=r.Ld if S==1 else r.Hd
   A=r.atr
   levels=[('hour',L)]
   if r.cont4:levels.append(('four',F))
   if r.Index.hour>=2:levels.append(('day',U))
   for kind,level in levels:
    dist=(r.close-level)*S/A
    if not .2<=dist<=6:continue
    rng=np.random.default_rng(ms+S+{'hour':2,'four':4,'day':6}[kind])
    for rand,lv in enumerate([level,r.close-S*A*rng.uniform(max(.2,np.floor(dist)),np.floor(dist)+1)]):
     T,br,back,depth,second,outside,end=event(t,b,a,j,k,lv,S,A)
     if T<0:continue
     D=t[T]+900000;w=end-1
     z=((a[w]+b[w])/2000-lv)*S/A
     state='plain' if br<0 else ('failed' if back<0 else 'fake')
     ix=t.searchsorted(t[T]-np.array([300000,60000]),'right')-1
     if ix[0]<0:continue
     p=(a[T]+b[T])/2000;old=(a[ix]+b[ix])/2000
     acc=S*((old[1]-p)-(old[0]-old[1])/4)/A
     spread=(a[w]-b[w])/1000
     ok=t[T]-t[ix[0]]<=310000 and D-t[w]<=5000 and np.diff(t[ix[0]:end]).max(initial=0)<=120000
     for mode in (['wait','instant'] if back>=0 else ['wait']):
      d=D if mode=='wait' else t[back]
      jj=t.searchsorted(d,'right')-1;mid=(b[jj]+a[jj])/2000
      for delay in [1000,3000]:
       u,v=t.searchsorted([d+delay,d+1800000+delay],'right')
       price=(a[u] if S==1 else b[u])/1000;close=(b[v] if S==1 else a[v])/1000
       paid=S*(close-price);cost=(a[u]-b[u]+a[v]-b[v])/2000
       fee=mid*(.0003 if delay==1000 else .0005)
       rows.append([ms,kind,S,rand,lv,A,r.drift<=.3 and r.cross>=3,r.cont4 and abs(F-L)<=.25*A,t[T],state,t[br] if br>=0 else 0,t[back] if back>=0 else 0,depth,second,outside/(end-T),z,acc,(T-ix[0])/300,(end-T)/900,(a[T]-b[T])/1000,spread,ok,mode,d,delay,t[u],t[v],price,close,paid+cost,cost,fee,paid-fee])
 del t,b,a
 pd.DataFrame(rows,columns='snap kind side rand level atr box multi touch state breach back depth second outside z acc before after initial spread ok mode D delay entry exit price close gross cost fee net'.split()).to_csv(dst,index=False)
 if i%12==11:print(month,flush=True)
guard()
