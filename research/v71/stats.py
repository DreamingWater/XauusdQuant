import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import pandas as pd,numpy as np
from sklearn.metrics import roc_auc_score as auc
from pathlib import Path
R=Path(__file__).resolve().parent
d=pd.read_csv(R.parent/'v70/results.csv',parse_dates=['time']);u=np.load(R/'grid.npz');y=u['y']
z=pd.read_csv(R/'nodes.csv');assert np.allclose(z.exit,y[z.id,z.minute//5])
d['status']=np.select([d.base.isna(),~u['ok'],d.year<2021],['V70_gap','grid_gap','history'],'test')
d['type']=np.select([(d.base>0)&(np.nanmin(y,axis=1)<=-20),(d.base>0)&(y[:,3]>=5),d.base>0,np.nanmax(y,axis=1)>=10,d.base<=-20],['C','A','B','D','E'],'F')
d.loc[~u['ok'],'type']='?'
models='Hist Simple Linear Light XGB Cat Avg Tick'.split()
for k in models+['Risk','Joint']:
 mask=(z.failAvg>=.4) if k=='Risk' else ((z.valueAvg< -2)&(z.failAvg>=.35)&(z.q50<0)) if k=='Joint' else (z['value'+k]< -2)
 first=z[mask].drop_duplicates('id').set_index('id')
 d[k]=first.exit.reindex(d.index).fillna(d.base).where(d.status=='test')
 d[k+'Min']=first.minute.reindex(d.index).fillna(120).where(d.status=='test')
d.to_csv(R/'signals.csv',index=False)
b=d[d.status=='test'];assert len(z)==8*len(b) and b.focus.sum()==185
rng=np.random.default_rng(71);w=np.zeros((20000,60));idx=rng.integers(60,size=(20000,20))
for k in range(3):np.add.at(w,(np.arange(20000)[:,None],(idx+k)%60),1)
rows=[];metrics=[];times=[];annual=[]
for group,t in [('All',b),('E7',b[b.event==7]),('E6',b[b.event==6]),('Pos',b[b.focus]),('P7',b[b.focus&(b.event==7)]),('P6',b[b.focus&(b.event==6)])]:
 h=z[z.id.isin(t.id)]
 for k in models:
  diff=h['value'+k]-h.value
  metrics.append([group,k,auc(h.win,h['win'+k]),auc(h.fail,h['fail'+k]),np.mean((h.fail-h['fail'+k])**2),np.sqrt(np.mean(diff**2)),abs(diff).mean(),diff.mean()])
 for m,r in h.groupby('minute'):
  times.append([group,m,len(r),auc(r.win,r.winAvg),auc(r.fail,r.failAvg),auc(r.win,r.winSimple),auc(r.fail,r.failSimple),*[(auc(o['r'+str(l)]>0,o['p'+str(l)]) if len(o:=r.dropna(subset=['r'+str(l)])) else np.nan) for l in [15,30,60]],(r.value.between(r.q10,r.q90)).mean(),r.value.mean(),r.valueAvg.mean()])
 month=(t.year-2021)*12+t.time.dt.month-1;n=w@np.bincount(month,minlength=60)
 for k in ['base','clock','structure']+models+['Risk','Joint']:
  v=t[k];delta=v-t.base;early=t[k+'Min']<120 if k!='base' else v.isna()
  def ci(q):
   s=w@np.bincount(month,weights=q,minlength=60)
   return np.quantile(s[n>0]/n[n>0],[.025/60,1-.025/60])
  yr=v.groupby(t.year).mean();annual.append([group,k,*yr])
  day=v.groupby(t.date).sum().idxmax()
  rows.append([group,k,len(t),early.sum(),v.mean(),delta.mean(),*ci(delta),*ci(v),v.median(),(v>0).mean(),v[v>0].sum()/-v[v<0].sum(),v.nsmallest(int(np.ceil(len(v)*.1))).mean(),v.nsmallest(len(v)-5).mean(),v[t.date!=day].mean(),v.mean()-3,(yr>0).sum(),v[t.year<2024].mean(),(delta[early]>0).sum(),delta[delta>0].sum(),-delta[delta<0].sum()])
for name,r,cols in [('annual',annual,'group rule y21 y22 y23 y24 y25'),('scores',rows,'group rule n early mean delta lo hi netlo nethi med win pf tail trim day stress years old better saved missed'),('metrics',metrics,'group model win fail brier rmse mae bias'),('times',times,'group minute n win fail simpleWin simpleFail m15 m30 m60 coverage actual pred')]:
 f=pd.DataFrame(r,columns=cols.split());f.to_csv(R/(name+'.csv'),index=False)
 if name=='scores':print(f[f.rule=='Avg'][['group','n','early','mean','delta','lo','hi','trim','pf','years']].round(2).to_string(index=False))
 if name=='metrics':print(f[f.group=='All'].round(4).to_string(index=False))

