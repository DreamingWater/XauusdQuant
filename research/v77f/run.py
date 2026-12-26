from pathlib import Path
import sys
O=Path(__file__).resolve().parent
sys.path.insert(0,str(O.parent/'v77d12'))
from replay import *
guard()
m=pd.read_parquet(P/'bars_checked/train_2016_2025/M5.parquet')
m=m[m.full_minutes&m.in_23h_window&~m.ambiguous_close&~m.ambiguous_open].set_index('available_utc')
assert m.index.year.min()==2016 and m.index.year.max()==2025 and m.index.is_monotonic_increasing and m.index.is_unique
o,h,l,c=[((m['bid_'+k]+m['ask_'+k])/2).values for k in ['open','high','low','close']]
T=m.index.asi8//1000000
@njit
def scan(n,T,o,h,l,c):
 out=[]
 for i in range(n,len(T)):
  if T[i]%86400000>20*3600000 or T[i]-T[i-n]!=n*300000:continue
  H=h[i-n:i].max();L=l[i-n:i].min();w=H-L;M=(H+L)/2
  if w<=0 or abs(c[i-1]-o[i-n])>.30*w:continue
  cross=0;up=0;down=0
  for j in range(i-n,i):
   if j>i-n and (c[j]>M)!=(c[j-1]>M):cross+=1
   if h[j]>=H-.15*w and h[j]>max(o[j],c[j]):up+=1
   if l[j]<=L+.15*w and l[j]<min(o[j],c[j]):down+=1
  if cross<3 or up<1 or down<1:continue
  if (l[i]<=L+.1*w)==(h[i]>=H-.1*w):continue
  s=1 if l[i]<=L+.1*w else -1
  edge=L if s==1 else H
  z=s*(c[i]-edge)/w
  if z>=.5 or z<-.25:continue
  ext=(l[i]-L)/w if s==1 else (H-h[i])/w
  wick=(min(o[i],c[i])-l[i] if s==1 else h[i]-max(o[i],c[i]))/max(.00001,h[i]-l[i])
  valid=up>=2 and down>=2 and abs(c[i-1]-o[i-n])<=.2*w
  out.append((T[i],s,L,H,z,ext,wick,valid,cross))
 return out
@njit
def sim(t,b,a,D,s,L,H,delay,bp):
 j=np.searchsorted(t,D)-1;u=np.searchsorted(t,D+delay,'right');v=np.searchsorted(t,D+3600000+delay,'right')
 if v>=len(t) or D-t[j]>5000 or t[u]-D>15000 or t[v]-D>3660000:return np.zeros((0,12))
 mid=(a[j]+b[j])/2000;fee=mid*bp/20000
 price=(a[u] if s==1 else b[u])*.001
 ans=np.zeros((5,12))
 for k in range(5):
  target=[1e9,(H+L)/2*s,(H if s>0 else -L),price*s+5,(H+L)/2*s][k]
  reason=0;ix=v
  for i in range(u,v):
   px=(b[i] if s==1 else a[i])*.001*s
   if px<=price*s-.35*(H-L):reason=1
   elif px>=target:reason=2
   elif k==4 and t[i]>=D+300000 and px<(L if s>0 else -H):reason=3
   if reason:
    ix=min(v,np.searchsorted(t,t[i]+delay,'right'));break
  close=(b[ix] if s>0 else a[ix])*.001
  ev=np.zeros((2,14))
  ev[0,0]=u;ev[1,0]=ix;ev[0,2]=1;ev[1,2]=-1;ev[0,3]=price;ev[1,8]=price
  ev[:,4]=fee;ev[:,12]=s;ev[0,9]=-fee;ev[1,9]=s*(close-price)-fee
  r=mark(t,b,a,ev,100000.,100000.)
  net=s*(close-price)-2*fee
  assert abs(r[0]-100000-net)<1e-7
  ans[k,:]=np.array([float(t[u]),float(t[ix]),price,close,net,2*fee,(a[u]-b[u]+a[ix]-b[ix])/2000,r[3],r[4],r[7]-1e5,r[8]-1e5,float(reason)])
 return ans
parts=[]
for n in [12,24,48,96,144]:
 g=pd.DataFrame(scan(n,T,o,h,l,c),columns='D side L H z ext wick valid cross'.split())
 g['hours']=n//12;parts.append(g)
d=pd.concat(parts).sort_values('D')
d['month']=pd.to_datetime(d.D,unit='ms').dt.strftime('%Y-%m')
d.to_csv(O/'signals.csv',index=False)
print(len(d),flush=True)
man=pd.read_csv(P/'R1_QA/train_2016_2025.csv');assert len(man)==120
for i,ref in enumerate(man.itertuples()):
 month=f'{2016+i//12}-{i%12+1:02}';dst=O/(month+'.csv')
 if dst.exists():continue
 guard();t,b,a=quotes(month,ref);rows=[]
 for D,hour,s,L,H in d.loc[d.month==month,['D','hours','side','L','H']].values:
  D=int(D);j=t.searchsorted(D)-1
  mid=(a[j]+b[j])/2000;cost=(a[j]-b[j])/1000+.0003*mid
  space=s*((H+L)/2-mid)/cost
  for sc,(delay,bp) in SC.items():
   for k,row in enumerate(sim(t,b,a,D,s,L,H,delay,bp)):rows.append([D,hour,sc,k,space,*row])
 pd.DataFrame(rows,columns='D hours sc rule space entry exit price close net fee spread dd floating low high reason'.split()).to_csv(dst,index=False)
 del t,b,a
 if i%12==11:print(month,flush=True)
