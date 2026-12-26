import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
import pandas as pd,numpy as np
from sklearn.metrics import roc_auc_score,average_precision_score
R=Path(__file__).resolve().parent;v=pd.read_csv(R/'oos.csv')
rng=np.random.default_rng(75);w=np.zeros((20000,60));idx=rng.integers(60,size=(20000,20))
for k in range(3):np.add.at(w,(np.arange(len(w))[:,None],(idx+k)%60),1)
def ci(t,y):
 m=(t.year-2021)*12+pd.to_datetime(t.date).dt.month-1
 n=w@np.bincount(m,minlength=60);a=w@np.bincount(m,weights=y,minlength=60)
 return np.quantile(a[n>0]/n[n>0],[.025/256,1-.025/256])
rows=[];metric=[];cost=[];annual=[];compare=[];lags=[]
for k,b in v.groupby('band'):
 for year,t in pd.concat([b,b.assign(year=0)]).groupby('year'):
  cost.append([k,year,len(t),t.inUSD.mean(),t.inUSD.median(),t.inUSD.quantile(.95),t.outUSD.mean(),t.spreadBP.mean(),t.slip1000.mean(),t.slip1000.quantile(.95),t.delay1000.median(),t.delay1000.quantile(.95)])
 for lag in ['0','100','300','1000','2000']:
  lags.append([k,lag,b['delay'+lag].median(),b['delay'+lag].quantile(.95),b['slip'+lag].mean(),b['net'+lag].mean(),b['net'+lag].mean()-3])
 for h in ['30','60','120','300']:
  y=b['y'+h];a=b['simple'+h];c=b['tick'+h];mask=c>=b['tickCut'+h]
  metric.append([k,h,len(y),y.mean(),roc_auc_score(y,a),roc_auc_score(y,c),average_precision_score(y,a),average_precision_score(y,c),mask.sum(),y[mask].mean(),y[mask].sum()/y.sum(),c[mask].mean(),(c-y).pow(2).mean()])
  for tag,t in [('all',b),('high',b[b.high]),('E6',b[b.high&(b.event==6)]),('E7',b[b.high&(b.event==7)]),('Pos',b[b.high&b.focus]),('strong',b[b.high&b.safe&(b.extendP>=.5)])]:
   for mode in (['simple','tick'] if tag in ['all','high'] else ['tick']):
    u=t[t[mode+h]>=t[mode+'Cut'+h]]
    if not len(u):continue
    y1=u.net;y2=u['short'+h];yr=y1.groupby(u.year).mean().reindex(range(2021,2026))
    rows.append([k,h,tag,mode,len(u),u.date.nunique(),u['y'+h].mean(),u.gross.mean(),u.spreadBP.mean(),u.net1000.mean(),u.net1000.mean()-1,y1.mean(),y2.mean(),(y1>0).mean(),y1.nsmallest(len(y1)-5).mean() if len(u)>5 else np.nan,y1[~u.segment.duplicated()].mean(),(yr>0).sum(),*ci(u,y1),*ci(u,y2)])
    annual.append([k,h,tag,mode,*yr])
    if tag=='high' and mode=='tick':
     compare.append([k,h,len(u),u.base.mean(),u.Avg.mean(),u.orig.mean(),u.origExit.mean(),u.net.mean(),u.lateNet.mean(),t.net.mean(),y2.mean()])
for name,r,cols in [('scores',rows,'band sec gate model n days precision gross spread cap fee1 net short win trim segment years lo hi slo shi'),('annual',annual,'band sec gate model y21 y22 y23 y24 y25'),('cost',cost,'band year n entry median p95 exit spread slip adverse ms ms95'),('lag',lags,'band lag median p95 slip cap net'),('metrics',metric,'band sec n rate base auc baseAP ap selected precision recall forecast brier'),('comparison',compare,'band sec n v70 v71 v72 v73 v74instant v74late v74all horizon')]:
 f=pd.DataFrame(r,columns=cols.split());f.to_csv(R/(name+'.csv'),index=False)
 if name=='metrics':print(f[['band','sec','rate','base','auc','precision','recall']].round(3).to_string(index=False))
 if name=='scores':print(len(f),sum(f.lo>0),sum(f.slo>0));print(f[(f.gate=='high')&(f.model=='tick')].nlargest(3,'net')[['band','sec','n','net','short','trim','lo']].round(2))
