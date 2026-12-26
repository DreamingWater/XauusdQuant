import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.metrics import roc_auc_score
R=Path(__file__).resolve().parent
v=pd.read_csv(R/'oos.csv');v=v[v.valid].copy()
v['hit']=v['first']!=0;v['high']=v.alert>=.6
v['month']=(v.year-2021)*12+pd.to_datetime(v.date).dt.month-1
def auc(t,x):
 return roc_auc_score(t,x) if len(np.unique(t))==2 else np.nan
def rate(t,k):
 a=t[t.hit];return (a['first']==a[k]).mean()
def path(t):
 a=t[t.hit];return [len(t),t.hit.mean(),(t['first']==1).mean(),(t['first']==-1).mean(),t.both.mean(),a.minute.median(),abs(a.minute-a.timeHat).mean(),auc(t.hit,1-t.pn),auc(a['first']==1,a.pu/(a.pu+a.pdn)),rate(t,'dir'),rate(t,'side'),(t.pn-(~t.hit).astype(int)).pow(2).mean(),t.pred.mean()]
rng=np.random.default_rng(73);w=np.zeros((20000,60));idx=rng.integers(60,size=(20000,20))
for k in range(3):np.add.at(w,(np.arange(20000)[:,None],(idx+k)%60),1)
rows=[];paths=[];annual=[];shapes=[]
for (j,k),t in v.groupby(['delay','band']):
 if j:
  for (e,sh),h in t[t.event>=5].groupby(['event','shape']):
   shapes.append([k,e,sh,len(h),h.hit.mean(),rate(h,'side'),rate(h,'dir'),h.origExit.mean(),h.struct.mean(),h.pred.mean(),h.both.mean()])
 for name,g in [('All',t),('E6',t[t.event==6]),('E7',t[t.event==7]),('Pos',t[t.focus]),('P6',t[t.focus&(t.event==6)]),('P7',t[t.focus&(t.event==7)]),('Break',t[t.event>=5])]:
  for sub,b in [('all',g),('high',g[g.high])]:
   paths.append([name,j,k,sub,*path(b)])
  for rule,col,side,b in [('orig','origExit','side',g),('model','pred','dir',g),('alert','pred','dir',g[g.high]),('select','pred','dir',g[g.action]),('structure','struct','ruleSide',g[g.high&g['shape'].isin(['held','reclaim','failed'])])]:
   if not len(b):continue
   y=b[col];mo=b.month
   def block(t,y):return w@np.bincount(t.month,weights=y,minlength=60)
   def ci(num,den):
    ok=den>0
    return np.quantile(num[ok]/den[ok],[.025/350,1-.025/350])
   val=block(b,y);lo,hi=ci(val,block(b,None));dl,dh=ci(val-block(g,g.base),block(g,None))
   dy=y.groupby(b.date).sum();yr=y.groupby(b.year).mean().reindex(range(2021,2026))
   rows.append([name,j,k,rule,len(b),len(dy),rate(b,side),(y>0).mean(),(b.gross*b[side]).mean(),y.mean(),y.sum()/len(g),lo,hi,y.mean()-3,y.nsmallest(len(y)-5).mean() if len(y)>5 else np.nan,y[b.date!=dy.idxmax()].mean(),y[~b.segment.duplicated()].mean(),sum(yr>0),b.base.mean(),b.Avg.mean(),b.orig.mean(),dl,dh,y.nsmallest(max(1,len(y)//10)).mean()])
   annual.append([name,j,k,rule,*yr])

for name,L,c in [('path',paths,'group delay band sub n hit up down both median mae auc dirAUC acc aligned brier net'),('scores',rows,'group delay band rule n days acc win gross mean per lo hi stress trim day segment years v70 v71 v72 dl dh tail'),('annual',annual,'group delay band rule y21 y22 y23 y24 y25'),('shapes',shapes,'band event shape n hit aligned acc orig struct model both')]:
 s=pd.DataFrame(L,columns=c.split())
 s.to_csv(R/(name+'.csv'),index=False)
 if name=='scores':
  print(s[(s.group=='All')&(s.rule=='select')][['delay','band','n','acc','gross','mean','lo','years']].round(3).to_string(index=False))
  print('positive',len(s[s['mean']>0]),'lower',len(s[s.lo>0]),'30days',len(s[(s.lo>0)&(s.days>=30)]))

