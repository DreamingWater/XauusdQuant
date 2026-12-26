import numpy as np,pandas as pd
from pathlib import Path
from sklearn.metrics import f1_score,confusion_matrix
R=Path(__file__).resolve().parent
z=np.load(R.parent/'v63/data.npz');s=np.load(R/'split.npz');sel=s['sel'];yr=z['year'];a=s['a'];o=s['o'];test=sel[yr[sel]>=2022];ix=z['idx'];D=z['D']
dates=pd.to_datetime(z['T'],utc=True);j=np.searchsorted(test,a);assert np.array_equal(test[j],a)
words=(R/'blind.txt').read_text(encoding='utf-8-sig').split();L=np.array([['urd'.index(v[0]),'urd'.index(v[1]),int('b' in v),int('x' in v)] for v in words])
_,first=np.unique(o,return_index=True);l=L[first];print('repeat',(l[o]==L).sum(0)-96)
X=D[ix[test,-1,None]+np.arange(-24,1)]
b=X[:,:20].reshape(len(test),-1,4);w=X[:,20:].reshape(len(test),-1,4)
def direction(x,old):
 c=x[:,:,3];v=np.isfinite(c);a=x[np.arange(len(x)),v.argmax(1),0];r=np.nanmax(x[:,:,1],1)-np.nanmin(x[:,:,2],1)
 u=v.cumsum(1)/v.sum(1)[:,None]
 def avg(m):return np.nanmean(np.where(m,c,np.nan),1)
 slope=(avg(u>.75)-avg(u<=.25))/r;net=(c[:,-1]-a)/r;rank=(avg(u>.9)-avg(u<=.1))/r
 q=.35*net+(.65*slope if old else .45*slope+.20*rank);cut=.32 if old else .30
 return np.where(q>cut,0,np.where(q< -cut,2,1))
# actual boundaries use hourly closes as in visual cards
hi=np.maximum(np.nanmax(b[:,:,3],1),b[np.arange(len(b)),np.isfinite(b[:,:,3]).argmax(1),0]);lo=np.minimum(np.nanmin(b[:,:,3],1),b[np.arange(len(b)),np.isfinite(b[:,:,3]).argmax(1),0])
pos=(w[:,-1,3]-lo)/(hi-lo)
br=np.where(pos>1,1,np.where(pos<0,-1,0))
def rev(h,u):return ((h==0)&(u==2)&(pos<.5))|((h==2)&(u==0)&(pos>.5))
def rel(h,u):return np.select([h==1,(h==0)&(u==2),(h==2)&(u==0),h==u],[0,1,2,3],4)
names=['区间','回调','反弹','延续','整理']
truth=rel(l[:,0],l[:,1])
def f(y,p,k=3):return f1_score(y,p,labels=np.arange(k),average='macro',zero_division=0)
def binary(y,p):return [(y&p).sum(),((~y)&p).sum(),(y&~p).sum()]
out=pd.DataFrame(dict(utc=dates[test],year=yr[test],low=lo,high=hi,position=pos,breakout=br))
df=pd.DataFrame(dict(id=first+1,utc=dates[a],year=yr[a],eye20=l[:,0],eye5=l[:,1],eyeRel=truth,eyeB=l[:,2],eyeX=l[:,3],breakout=br[j]))
pred={};logs=[]
for name in ['oldRule','newRule']:
 pred[name]=np.stack([direction(x,name=='oldRule') for x in [b,w]],1)
for k in ['base','gap','aug','mirror','deep']:
 pp=[]
 for seed in [58,59,60]:
  r=np.load(R/(k+str(seed)+'.npz'));pp.append(r['p']);logs.append([k,seed,r['log'].argmax()+1,r['log'].max(),float(r['seconds'])])
 prob=np.mean(pp,0)
 pred[k]=prob[:,:2].argmax(2)
 if k in ['mirror','deep']:pred[k+'F']=prob[:,2:].argmax(2)
rows=[];yearly=[];matrix=[];events=[];counts=[]
for k,p in pred.items():
 h,u=p.T;rel0=rel(h,u);x=rev(h,u);r=rel0[j];hh=h[j];uu=u[j]
 for target in [out,df]:
  for suffix,arr in zip(['20','5','Rel','X'],[h,u,rel0,x.astype(int)]):target[k+suffix]=arr if target is out else arr[j]
 cm=confusion_matrix(l[:,0],hh,labels=[0,1,2])
 rows.append([k,sum(hh==l[:,0]),f(l[:,0],hh),cm[2,2],cm[:,2].sum()-cm[2,2],sum(uu==l[:,1]),sum((hh==l[:,0])&(uu==l[:,1])),sum(truth==r),f(truth,r,5)])
 for i,line in enumerate(cm):matrix.append([k,i,*line])
 for y in range(2022,2026):
  m=yr[a]==y;yearly.append([k,y,sum(hh[m]==l[m,0]),sum(uu[m]==l[m,1]),sum(r[m]==truth[m]),sum((l[m,0]==2)&(hh[m]==2)),sum(l[m,0]==2)])
 for i,name in enumerate(names):events.append([k,name,*binary(truth==i,r==i)])
 events.append([k,'反转候选',*binary(l[:,3]==1,x[j])])
 counts.append([k,*np.bincount(rel0,minlength=5),sum(x)])
events.append(['close','突破',*binary(l[:,2]==1,br[j]!=0)])
for file,tbl,cols in [('scores',rows,'model bg macro down falseDown near both relation relF'),('byyear',yearly,'model year bg near relation down nDown'),('confusion',matrix,'model truth up sideways down'),('events',events,'model event TP FP FN'),('counts',counts,'model range pull rebound follow pause reversal'),('logs',logs,'model seed epoch val sec')]:
 d=pd.DataFrame(tbl,columns=cols.split());d.to_csv(R/(file+'.csv'),index=False,encoding='utf-8-sig')
 if file=='scores':print(d.round(3).to_string(index=False))
out.to_csv(R/'all.csv',index=False);df.to_csv(R/'audit.csv',index=False)
print('break',events[-1]);print(np.bincount(truth),l[:,3].sum())
print('selected',pd.DataFrame(logs).groupby(0)[3].mean())
