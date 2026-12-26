import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from fitdata import *
from sklearn.metrics import roc_auc_score
def auc(y,p):return roc_auc_score(y,p) if len(np.unique(y))==2 else np.nan
rows=[];scores=[];annual=[]
rng=np.random.default_rng(72);w=np.zeros((20000,60));idx=rng.integers(60,size=(20000,20))
for k in range(3):np.add.at(w,(np.arange(20000)[:,None],(idx+k)%60),1)
for (j,h),v in z.groupby(['delay','end']):
 for name,t in [('All',v),('Break',v[v.event>=5]),('E7',v[v.event==7]),('E6',v[v.event==6]),('Pos',v[v.focus]),('P6',v[v.focus&(v.event==6)]),('P7',v[v.focus&(v.event==7)])]:
  b=t[t.alert>=.6];u=t[t.big]
  rows.append([name,j,h,len(t),t.big.mean(),auc(t.big,t.alert),len(b),b.big.mean(),auc(t.up,t.direct),auc(b.up,b.direct),auc(b.up,b.special),auc(u.up,u.special),((t.direct>.5)==t.up).mean(),((b.special>.5)==b.up).mean()])
  if h!=120:continue
  base=d.loc[t.id,'base'].values;avg=d.loc[t.id,'Avg'].values
  mm=(t.year.values-2021)*12+pd.to_datetime(t.date).dt.month.values-1
  n=w@np.bincount(mm,minlength=60)
  for rule,side,mask in [('orig',t.side,t.id>=0),('direct',np.sign(t.direct-.5),t.id>=0),('alertDirect',np.sign(t.direct-.5),(t.alert>=.6)&(abs(t.direct-.5)>=.05)),('two',np.sign(t.special-.5),(t.alert>=.6)&(abs(t.special-.5)>=.05)),('confirm',t.side,(t.alert>=.6)&((t.special-.5)*t.side>=.05))]:
   y=np.where(side>0,t.long,t.short);keep=mask.values;v0=np.where(keep,y,0);p=y[keep]
   if not len(p):continue
   def ci(val,den):
    a=w@np.bincount(mm,weights=val,minlength=60)
    return np.quantile(a[den>0]/den[den>0],[.025/140,1-.025/140])
   l,r=ci(v0-base,n);lo,hi=ci(v0,w@np.bincount(mm,weights=keep.astype(float),minlength=60))
   yr=pd.Series(v0).groupby(t.year.values).mean()
   scores.append([name,j,rule,len(p),len(set(t.date[keep])),(side[mask]>0).mean(),((side[mask]>0)==t.up[mask]).mean(),(p>0).mean(),p.mean(),p.mean()-3,np.sort(p)[:-5].mean() if len(p)>5 else np.nan,lo,hi,v0.mean(),(v0-base).mean(),l,r,(v0-avg).mean(),sum(yr>0),base[keep].mean()])
   annual.append([name,j,rule,*yr])
for fn,data,cols in [('metrics',rows,'group delay end n rate auc alerts precision direct gatedDirect gatedSpecial actualBig acc gateAcc'),('scores',scores,'group delay rule n days long accuracy win mean stress trim lo hi per delta lower upper vs71 years matched'),('years',annual,'group delay rule y21 y22 y23 y24 y25')]:
 f=pd.DataFrame(data,columns=cols.split());f.to_csv(R/(fn+'.csv'),index=False)
 if fn=='scores':print(f[(f.group=='All')&f.rule.isin(['orig','two','confirm'])][['delay','rule','n','accuracy','mean','per','years']].round(3).to_string(index=False));print('positive lower',sum(f.lo>0))

