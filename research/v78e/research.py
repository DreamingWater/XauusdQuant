from match import *
from replay import quotes
import hashlib
d=pd.read_csv(O/'frozen.csv')
print(hashlib.sha256((O/'frozen.csv').read_bytes()).hexdigest(),flush=True)
d['month']=pd.to_datetime(d.D,unit='ms').dt.strftime('%Y-%m')
refs=pd.read_csv(P/'R1_QA/train_2016_2025.csv')
assert len(refs)==120
out=[];minute={}
for i,ref in enumerate(refs.itertuples()):
 month=f'{2016+i//12}-{i%12+1:02}'
 if i%12==0:guard();print(month,flush=True)
 t,b,h=quotes(month,ref)
 for r in d[d.month==month].itertuples():
  j=t.searchsorted(r.D);u=t.searchsorted(r.D+3610001)
  T=t[j:u]-r.D;B=b[j:u]*.001;H=h[j:u]*.001
  if r.D-t[j-1]>5000 or abs((b[j-1]+h[j-1])*.0005-r.mid)>1e-6 or abs((.001*(h[j-1]-b[j-1])+r.mid*.0003)/r.atr-r.cost)>1e-6:continue
  for delay,bp in [(1000,3),(3000,5)]:
   l=T.searchsorted(delay);end=T.searchsorted(3600000+delay)
   if end>=len(T) or T[end]>3605000+delay or T[l]>delay+5000 or np.diff(np.r_[0,T[:end+1]]).max()>60000:continue
   for mult in [1,-1]:
    s=r.side*mult;en=H if s==1 else B;ex=B if s==1 else H
    E=en[l];fee=E*bp*.0001
    y=s*(ex-E)-fee;x=y[l:T.searchsorted(3600000,'right')];A=r.atr
    a1=np.flatnonzero((x>=2*A)|(x<=-A))
    p=l+a1[0] if len(a1) else end
    m=T.searchsorted(T[p]+delay) if p<end else end
    hit=0 if p==end else np.sign(y[p])
    out.append([r.key,r.draw,delay,mult,E,y[end],x.max()/A,-x.min()/A,hit,y[m],T[m],T[end],s*((B[end]+H[end])-(B[l]+H[l]))/2])
    if delay==1000 and mult==1:minute[f'{r.key}-{r.draw}']=np.round(y[T.searchsorted(np.arange(1,61)*60000,'right')-1]/A,5)
 del t,b,h
pd.DataFrame(out,columns='key draw delay mult E net mfe mae hit bracket exitms endms midmove'.split()).to_csv(O/'out.csv',index=False)
np.savez(O/'minute.npz',keys=list(minute),values=list(minute.values()))
guard()
