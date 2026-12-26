from freeze import *
from replay import quotes
g=pd.read_csv(O/'fixed.csv')
refs=pd.read_csv(P/'R1_QA/train_2016_2025.csv')
assert len(refs)==120
out=[];series={}
for i,ref in enumerate(refs.itertuples()):
 mo=f'{2016+i//12}-{i%12+1:02}'
 if i%12==0:guard();print(mo,flush=True)
 t,b,h=quotes(mo,ref)
 for r in g[g.date.str.startswith(mo)].itertuples():
  j,u=t.searchsorted([r.D,r.D+3610001])
  if j==0 or r.D-t[j-1]>5000 or abs((b[j-1]+h[j-1])*.0005-r.mid)>1e-6 or h[j-1]<=b[j-1]:continue
  T=t[j:u]-r.D;B=b[j:u]*.001;H=h[j:u]*.001;A=r.atr
  cost=((h[j-1]-b[j-1])*.001+r.mid*.0003)/A
  for lag in (1000,3000):
   k,m,n=T.searchsorted([lag,1800000,3600000+lag])
   if n>=len(T) or T[k]>lag+5000 or T[n]>3605000+lag or np.diff(np.r_[0,T[:n+1]]).max()>60000:continue
   E=B[k];fee=E*(.0003 if lag==1000 else .0005)
   y=E-H-fee
   x=y[k:m]/A
   net=y[n]
   def idx(mask):
    pos=np.flatnonzero(mask)
    return int(pos[0]) if len(pos) else len(x)
   hit=idx(x>=3);adv=idx(x<=-1)
   p=k+min(hit,adv)
   ex=T.searchsorted(T[p]+lag) if p<m else T.searchsorted(1800000+lag)
   if r.key>0 and lag==1000:
    series[str(r.key)]=y[T.searchsorted(np.arange(1,361)*10000,'right')-1]/A
   out.append([r.key,lag,cost,E,net,net/A,T[n],x.max(),-x.min(),hit<len(x),hit<adv,adv<hit,y[ex],T[ex],T[k+hit]/60000 if hit<len(x) else np.nan,y[k:k+hit+1].min()/A if hit<len(x) else np.nan])
 del t,b,h
pd.DataFrame(out,columns='key lag cost entry net R duration mfe mae fast clean fail barrier bt minute minBefore'.split()).to_csv(O/'results.csv',index=False)
np.savez(O/'series.npz',**series)
guard()
