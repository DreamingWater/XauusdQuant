import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
import pandas as pd,numpy as np
R=Path(__file__).resolve().parent
d=pd.read_csv(R/'signals.csv');d=d[d.status=='test']
v=pd.read_csv(R/'oos.csv')
rng=np.random.default_rng(74);w=np.zeros((20000,60));idx=rng.integers(60,size=(20000,20))
for k in range(3):np.add.at(w,(np.arange(len(w))[:,None],(idx+k)%60),1)
def block(t,y):
 m=(t.year-2021)*12+pd.to_datetime(t.date).dt.month-1
 return w@np.bincount(m,weights=y,minlength=60)
def ci(a,n):
 r=a[n>0]/n[n>0]
 return np.quantile(r,[.025/336,1-.025/336])
def group(t,k):
 if k=='All':return t
 if k=='Pos':return t[t.focus]
 return t[(t.event==int(k[1]))&(t.focus if k[0]=='P' else True)]
rows=[];ann=[];counts=[]
for key in ['All','Pos','E6','E7','P6','P7']:
 base=group(d,key);N=block(base,None);B=block(base,base.base)
 for k,t in group(v,key).groupby('band'):
  for rule,b in [('touch',t),('hold',t[t.hold]),('compress',t[t.compress]),('accel',t[t.accel]),('safe',t[t.safe]),('joint',t[t.joint]),('strong',t[t.safe&(t.extendP>=.5)])]:
   late=rule in ['hold','compress','accel','joint']
   for gate,u in [('all',b),('high',b[b.high])]:
    u=u.dropna(subset=['lateNet' if late else 'net'])
    if not len(u):continue
    y=u.lateNet if late else u.net;gross=u.lateGross if late else u.gross
    val=block(u,y);lo,hi=ci(val,block(u,None));dl,dh=ci(val-B,N)
    day=y.groupby(u.date).sum();yr=y.groupby(u.year).mean().reindex(range(2021,2026))
    rows.append([key,k,rule,gate,len(u),len(day),len(u)/len(base),u.sweep.mean(),(gross>0).mean(),(y>0).mean(),gross.mean(),(gross-y).mean(),y.mean(),y.median(),y.sum()/len(base),y.mean()-3,y.nsmallest(len(y)-5).mean() if len(y)>5 else np.nan,y[u.date!=day.idxmax()].mean(),y[~u.segment.duplicated()].mean(),(yr>0).sum(),lo,hi,dl,dh,u.base.mean(),u.Avg.mean(),u.origExit.mean(),u.net.mean(),-gross.mean()*2+y.mean(),(y-gross).mean(),y.nsmallest(int(np.ceil(len(y)*.1))).mean()])
    ann.append([key,k,rule,gate,*yr])
    if key=='All':
     counts.append([k,rule,gate,len(day),day.size,u.groupby('date').size().max(),len(u)/d.date.nunique()])
s=pd.DataFrame(rows,columns='group band rule gate n days coverage sweep accuracy win gross cost mean median per stress trim day segment years lo hi dl dh v70 v71 v73 instant reverse random tail'.split())
s.to_csv(R/'scores.csv',index=False)
pd.DataFrame(ann,columns='group band rule gate y21 y22 y23 y24 y25'.split()).to_csv(R/'annual.csv',index=False)
pd.DataFrame(counts,columns='band rule gate active days peak perSignalDate'.split()).to_csv(R/'counts.csv',index=False)
print(len(s),sum(s['mean']>0),sum(s.lo>0),sum((s.lo>0)&(s.days>=30)))
print(s[(s.group=='All')&(s.gate=='high')].nlargest(6,'mean')[['band','rule','n','mean','years','trim','lo']].round(3).to_string(index=False))
