from pathlib import Path
import pandas as pd,numpy as np
from sklearn.metrics import roc_auc_score,r2_score
R=Path(__file__).resolve().parent
d=pd.read_csv(R/'signals.csv',parse_dates=['time']).query('year>=2021').copy()
d['raw']=True;d['rank']=d.seq.clip(upper=4);d['phase']=np.where(d.year<=2023,'21-23','24-25')
days=pd.DataFrame(index=pd.read_csv(R/'dates.csv').date);days=days.loc['2021':]
rng=np.random.default_rng(69);w=np.zeros((20000,60));u=rng.integers(60,size=(20000,20))
for k in range(3):np.add.at(w,(np.arange(len(u))[:,None],(u+k)%60),1)
def solo(g):
 t=g.time.astype('int64').values;pos=[];i=0
 while i<len(t):
  pos.append(i);i=t.searchsorted(t[i]+122*60*10**9)
 return g.iloc[pos]
def stats(g,ci=False):
 t=g.dropna(subset=['n120']);y=t.n120;mo=(t.year-2021)*12+t.time.dt.month-1
 low=np.nan
 if ci and len(t):
  den=w@np.bincount(mo,minlength=60);low=np.quantile((w@np.bincount(mo,weights=y,minlength=60))/np.maximum(1,den),.025/14)
 b=g.drop_duplicates('segment');v=solo(g)
 return dict(n=len(g),days=g.date.nunique(),ok=len(t),win=t.win.mean(),loss=t.loss.mean(),net=y.mean(),only=y.mean()+3,stress=y.mean()-3,years=sum(t.groupby('year').n120.mean()>0),segments=len(b),segNet=b.n120.mean(),solo=len(v),soloNet=v.n120.mean(),low=low,m30=g.n30.mean(),m60=g.n60.mean(),m240=g.n240.mean())
rows=[];groups=[]
for name in ['raw','R50','Q']:
 a=d[d[name]];days[name]=a.groupby('date').size().reindex(days.index,fill_value=0)
 days[name+'Seg']=a.groupby('date').segment.nunique().reindex(days.index,fill_value=0)
 days[name+'Solo']=solo(a).groupby('date').size().reindex(days.index,fill_value=0)
 rows.append(dict(rule=name,**stats(a)))
 for cols in ['year','event','state side','phase state side','period','rank','year event','state side event']:
  for k,g in d.groupby(cols.split()):
   b=g[g[name]];groups.append(dict(rule=name,group=cols,key='/'.join(map(str,k if isinstance(k,tuple) else [k])),**stats(b,name=='Q' and cols in ['event','state side'])))
g=pd.DataFrame(groups);g['pass']=(g.days>=100)&(g.years>=4)&(g[['low','stress','segNet','soloNet']]>0).all(axis=1)
g.to_csv(R/'groups.csv',index=False);days.to_csv(R/'daily.csv');s=pd.DataFrame(rows);s.to_csv(R/'overall.csv',index=False)
print(s.round(2).to_string(index=False));print(days.agg(['mean','max']).round(2));print(g[g.group.eq('state side')][['rule','key','n','net','loss']].round(2).to_string(index=False))
t=d.dropna(subset=['n120']);r=[]
for m in ['linear','light','xgb','p']:
 r.append([m,roc_auc_score(t.loss,t[m+'loss']),roc_auc_score(t.win,t[m+'win']),r2_score(t.n120,t[m+'n120'])])
pd.DataFrame(r,columns=['model','lossAUC','winAUC','R2']).to_csv(R/'metrics.csv',index=False);print(r[-1])
