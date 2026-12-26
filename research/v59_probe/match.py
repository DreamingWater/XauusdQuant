from pathlib import Path
import pandas as pd,numpy as np
R=Path(__file__).parent;g=pd.read_csv(R/'structure.csv')
g['dist']=pd.cut(g.depth.abs(),[0,.025,.05,.1,.2,.4,1,100],include_lowest=True)
g['ratio2']=pd.cut(g.pull,[0,.1,.25,.5,1,100])
for l,r in [('sustain','fresh'),('reclaim','intact')]:
 out=[]
 for k,h in g.groupby(['year','side','dist','ratio2'],observed=True):
  a=h[h.state==l];b=h[h.state==r]
  n=min(len(a),len(b))
  if n:out.append([n,*(a[['resume12','still']].mean()-b[['resume12','still']].mean())])
 v=np.array(out);print(l,r,v[:,0].sum(),np.average(v[:,1:],axis=0,weights=v[:,0]))
pd.DataFrame(g.groupby(['year','state'],observed=True).resume12.mean()).to_csv(R/'annual.csv')
d=np.load(R.parent/'v59/data.npz');m=pd.read_csv(R/'results.csv')
for k,w in [('L',d['A'][:,-12:]),('B',d['B'][:,1:])]:
 p=np.column_stack([w[:,0,0],w[:,:,3]]);net=p[:,-1]-p[:,0];v=m[k+'mix'].values
 for name,q in [('net',net/p[:,0]*1e4),('range',net/np.ptp(p,axis=1)),('eff',net/abs(np.diff(p)).sum(1)),('rms',net/np.linalg.norm(np.diff(p),axis=1))]:
  a=(m.year<2024)&(v>=0);b=(m.year==2025)&(v>=0)
  pred=lambda h:np.where(abs(q)<=h,1,1-np.sign(net))
  th=max(np.quantile(abs(q[a]),np.arange(100)/100),key=lambda h:np.mean(pred(h)[a]==v[a]))
  print(k,name,round(th,3),sum(pred(th)[b]==v[b]),b.sum())
