import os
for name in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[name]='1'
import numpy as np,pandas as pd
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score,confusion_matrix
R=Path(__file__).resolve().parent
z=np.load(R/'batch.npz');ix=z['y']==2025;ts=pd.to_datetime(z['ts'][ix],utc=True);y=z['l'][ix]
g=pd.read_csv(R.parent/'v59_probe/results.csv');v=z['vl'];yr=z['vy'];tr=(yr<=2023)&(v>=0);va=(yr==2024)&(v>=0);te=(yr==2025)&(v>=0)
def f(a,b):return f1_score(a,b,average='macro',labels=[0,1,2],zero_division=0)
def probe(x):
 best=-1
 for c in [.01,.1,1,10]:
  clf=make_pipeline(StandardScaler(),LogisticRegression(C=c,max_iter=1000)).fit(x[tr],v[tr])
  sc=f(v[va],clf.predict(x[va]))
  if sc>best:best=sc;p=clf.predict_proba(x[te]);reg=c
 return p,reg
def scores(a,b):return [f(i,j) for i,j in zip(a.T,b.T)]
K=['A','Aplus','B','C','C4','D']
if __name__=='__main__':
 rows=[];quarter=[];cm=[];pp=pd.DataFrame(dict(utc=ts));vv=g.loc[te,['time','Lmix','V57','V58','Lnew']].copy()
 for j in range(3):pp['truth'+str(j)]=y[:,j]
 for k in K:
  ps=[];vs=[]
  for seed in [58,59,60,'avg']:
   if seed!='avg':
    file=R/(k+str(seed)+'.npz')
    if not file.exists():break
    r=np.load(file);p=r['p'];q,reg=probe(r['emb']);ps.append(p);vs.append(q)
    log=r['log'];stop=int(r['stop']);assert np.isfinite(log).all() and stop==log[:,2:].mean(1).argmax()
    meta=[stop+1,log[stop,2:].mean(),float(r['seconds']),reg]
   else:
    p=np.mean(ps,0);q=np.mean(vs,0);meta=[None]*4
   b=p.argmax(2);u=q.argmax(1);s=scores(y,b)
   rows.append([k,seed,int(r['params']),*s,np.mean(s),f(v[te],u),(v[te]==u).mean(),*meta])
   if seed=='avg':
    vv[k]=u
    for j in range(3):
     pp[k+str(j)]=b[:,j]
     for i,line in enumerate(confusion_matrix(y[:,j],b[:,j])):cm.append([k,j,i,*line])
    for i in range(1,5):
     h=ts.quarter==i;quarter.append([k,i,h.sum(),*scores(y[h],b[h])])
 df=pd.DataFrame(rows,columns='model seed params structure power timing mean directionF directionAcc epoch val seconds reg'.split())
 print(df[df.seed=='avg'].round(4).to_string(index=False))
 print(tr.sum(),va.sum(),te.sum(),[(name,(vv[name]==v[te]).sum(),f(v[te],vv[name])) for name in ['V57','V58','Lnew']])
 if len(rows)==24:
  for name,tbl in zip(['scores','quarter','pred','visual','confusion'],[df,pd.DataFrame(quarter,columns='model quarter N structure power timing'.split()),pp,vv,pd.DataFrame(cm,columns='model task truth p0 p1 p2'.split())]):tbl.to_csv(R/(name+'.csv'),index=False)
