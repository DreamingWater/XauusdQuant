from pathlib import Path
import pandas as pd,numpy as np
R=Path(__file__).resolve().parent;P=R.parent
rows=[]
def add(name,win,time,y,p,ref):
 pred=p.argmax(1);assert np.array_equal(pred,ref),name
 a=pd.DataFrame(dict(model=name,win=win,time=time,y=y,pred=pred,conf=p.max(1),rangeP=p[:,1]))
 rows.append(a[a.y>=0])
g=pd.read_csv(P/'v59/pred.csv');q=g.year==2025;v=np.load(R/'short.npz')
for k in 'LBS':
 for label in ['','0','1']:
  add('59'+k+label,{'L':'M5','B':'M15','S':'relation'}[k],g.time[q],g[k+label][q],v[k][q],g[k+'new'][q])
z=np.load(P/'v63/data.npz');ix=np.searchsorted(z['T'][z['year']==2025],z['T'][z['a']])
g=pd.read_csv(P/'v63/audit.csv')
for k in [0,2,4,6]:
 prob=np.mean([np.load(P/f'v63/m{k}_{i}.npz')['p'] for i in [58,59,60]],0)[ix]
 for j,l in enumerate([1,5,10,20]):
  h=g[g.days==l]
  for f in [0,1]:
   n=str(k)+'SF'[f];add('63'+n,str(l)+'d',h.utc,h.visual,prob[:,f,j],h[n])
g=pd.read_csv(P/'v64/audit.csv');ix=np.searchsorted(pd.read_csv(P/'v64/all.csv').utc,g.utc)
for mode in ['base','gap','aug','mirror','deep']:
 prob=np.mean([np.load(P/f'v64/{mode}{i}.npz')['p'] for i in [58,59,60]],0)[ix]
 for j,l in enumerate([20,5,20,5]):
  n=mode+('F' if j>=2 else '')
  if n+str(l) in g:add('64'+n,str(l)+'d',g.utc,g['eye'+str(l)],prob[:,j],g[n+str(l)])
a=pd.concat(rows);a.to_csv(R/'visual.csv',index=False)
out=[]
for (n,w),t in a.groupby(['model','win']):
 for keep in [100,50,20,10,5,1]:
  b=t.nlargest(int(np.ceil(len(t)*keep/100)),'conf');y=b[b.pred==1]
  out.append([n,w,keep,len(b),b.conf.mean(),(b.y==b.pred).mean(),len(y),(y.y==1).mean(),sum(y.y==1)/max(1,sum(t.y==1)),b.pred.nunique()])
s=pd.DataFrame(out,columns='model win keep n score acc ranges precision recall classes'.split());s.to_csv(R/'select.csv',index=False)
print(s[s.model.isin(['59L','59B','59L0','59B0','64mirrorF'])&s.keep.isin([100,50,20])].round(3).to_string(index=False))
