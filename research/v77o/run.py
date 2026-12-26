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
def scan(t,b,a,j,k,L,S,A):
 T=B=R=Y=-1
 for i in range(j,k):
  if ((a[i]+b[i])*.0005-L)*S/A<=.1:T=i;break
 if T>=0:
  low=100.
  for i in range(T,np.searchsorted(t,t[T]+900000,'right')):
   x=((a[i]+b[i])*.0005-L)*S/A
   if x<=-.15 and B<0:B=i
   if B>=0:
    low=min(low,x)
    if x>=.05:R=i;break
    if Y<0 and x-low>=.1 and x<0:Y=i
 return T,B,R,Y
@njit
def trade(t,b,a,D,E,S,delay,bp):
 j=np.searchsorted(t,D,'right')-1
 u=np.searchsorted(t,D+delay,'right')
 v=np.searchsorted(t,max(E,t[u])+delay,'right')
 price=a[u] if S==1 else b[u]
 close=b[v] if S==1 else a[v]
 fee=(a[j]+b[j])*.0005*bp/10000
 net=S*(close-price)/1000-fee
 best=worst=net
 for i in range(u,v):
  p=S*((b[i] if S==1 else a[i])-price)/1000-fee
  best=max(best,p);worst=min(worst,p)
 return t[u],t[v],price/1000,close/1000,S*((a[v]+b[v])-(a[u]+b[u]))*.0005,fee,net,best,worst,max(t[u]-D,t[v]-max(E,t[u]))-delay
man=pd.read_csv(P/'R1_QA/train_2016_2025.csv');assert len(man)==120
for i,ref in enumerate(man.itertuples()):
 month=f'{2016+i//12}-{i%12+1:02}';dst=O/(month+'.csv')
 if dst.exists():continue
 guard();t,b,a=quotes(month,ref);rows=[];paths=[]
 def mid(q):return (a[q]+b[q])*.0005
 for r in f[(f.index.year==2016+i//12)&(f.index.month==i%12+1)].itertuples():
  ms=r.Index.value//1000000
  j,k=t.searchsorted([ms,ms+1800000],'right')
  if k==j or t[-1]<=ms+4600000:continue
  for S,L in [(1,r.L12),(-1,r.H12)]:
   A=r.atr;dist=(r.close-L)*S/A
   if not .2<=dist<=6:continue
   T,B,R,Y=scan(t,b,a,j,k,L,S,A)
   touch,br,back,bounce=[int(t[q]) if q>=0 else 0 for q in (T,B,R,Y)]
   state='fake' if back else 'fail' if br else 'plain' if touch else 'miss'
   def play(name,D,E,side):
    for delay,bp in [(1000,3),(3000,5)]:
     rows.append([ms,S,state,name,D,E,side,delay,*trade(t,b,a,D,E,side,delay,bp)])
   play('approach',ms,touch or ms+1800000,-S)
   if touch:
    end=touch+900000
    play('touch',touch,touch+1800000,S)
    play('push',touch,br or end,-S)
   if br:
    play('recover',br,back or end,S)
    play('pierce',br,br+1800000,S)
   if bounce:
    play('early',bounce,back or end,S)
    play('bounce',bounce,bounce+1800000,S)
   vals=[np.nan]*6
   if back:
    play('wait',end,end+1800000,S)
    for n in (1,5,15,30):play('post'+str(n),back,back+n*60000,S)
    H=t.searchsorted(back+1800000,'right')-1
    vals=[S*(r.close-mid(B)),S*(mid(T)-mid(B)),S*(mid(R)-mid(B)),S*(mid(H)-mid(R)),S*(mid(R)-mid(np.argmin(S*(a[B:R+1]+b[B:R+1]))+B)),(back-br)/1000]
   paths.append([ms,S,L,A,state,touch,br,back,bounce,*vals])
 pd.DataFrame(paths,columns='snap S level atr state touch br back bounce pre push recover post trough seconds'.split()).to_csv(O/('p'+month+'.csv'),index=False)
 pd.DataFrame(rows,columns='snap S state tag D E side delay entry exit price close gross fee net mfe mae lag'.split()).to_csv(dst,index=False)
 del t,b,a
 if i%12==11:print(month,flush=True)
guard()

