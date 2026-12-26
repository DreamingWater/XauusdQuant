from pathlib import Path
import pandas as pd,numpy as np
from sklearn.metrics import roc_auc_score,r2_score
R=Path(__file__).resolve().parent
d=pd.read_csv(R/'oof.csv',parse_dates=['time']);fold=[];pars=[]
for year in range(2021,2026):
 a=d[d.time<pd.Timestamp(str(year),tz='UTC')-pd.Timedelta(days=7)].copy();b=d[d.year==year].copy()
 for u in [a,b]:
  u['riskScore']=np.mean([np.searchsorted(np.sort(a[k]*s),u[k]*s)/len(a) for k,s in [('pinvalid',1),('ploss',1),('q10',-1)]],0)
 for k,t in [('pnet120','net120'),('scaled','net120'),('pwin','win'),('pinvalid','invalid'),('ploss','loss')]:
  beta=np.clip(a[k].cov(a[t])/a[k].var(),0,1);v=a[t].mean()+beta*(b[k]-a[k].mean())
  b['cal'+k]=v if t=='net120' else v.clip(0,1)
  pars.append([year,k,len(a),beta,a[t].mean(),a[k].mean()])
 b['first']=True
 for q in [.25,.5,.75]:b['r'+str(int(100*q))]=b.riskScore<=a.riskScore.quantile(q)
 b['positive']=b.calpnet120>0;b['main']=b.positive&b.r50
 b['relative']=b.r50&(b.calpnet120>a.net120.mean()+pars[-5][3]*(a.pnet120.median()-a.pnet120.mean()))
 fold.append(b)
p=pd.concat(fold);p['date']=p.time.dt.strftime('%Y-%m-%d');assert p.time.is_monotonic_increasing
p.to_csv(R/'pred.csv',index=False);pd.DataFrame(pars,columns='year key n slope avg forecast'.split()).to_csv(R/'params.csv',index=False)
base=p.drop_duplicates('date').set_index('date').net120
mn=pd.to_datetime(base.index);month=(mn.year-2021)*12+mn.month-1
rng=np.random.default_rng(68);i=rng.integers(60,size=(20000,20));W=np.zeros((20000,60))
for k in range(3):np.add.at(W,(np.arange(len(i))[:,None],(i+k)%60),1)
def low(y):
 n=W@np.bincount(month,weights=y.notna(),minlength=60);v=W@np.bincount(month,weights=y.fillna(0),minlength=60)
 return np.quantile(v/np.maximum(n,1),.025/7) if y.notna().any() else np.nan
rows=[];trades=[];daily=pd.DataFrame(index=base.index);ann=[]
for k in ['first','r75','r50','r25','relative','positive','main']:
 g=p[p[k]].drop_duplicates('date').copy();g['strategy']=k;trades.append(g)
 y=g.set_index('date').net120.reindex(base.index);daily[k]=y
 v=y.dropna();diff=y.fillna(0)-base
 by=g.groupby('year').net120.agg(['size','mean','sum']).reindex(range(2021,2026));by['size']=by['size'].fillna(0);by['strategy']=k;ann.append(by)
 rows.append([k,*by['size'],len(v),g.win.mean(),g.loss.mean(),g.invalid.mean(),v.mean(),v.mean()+3,v.mean()-3,g.delay.mean(),v.sort_values().iloc[:-5].mean(),sum(by['mean']>0),low(y),diff.mean(),low(diff),v.sum()/len(base)])
s=pd.DataFrame(rows,columns='rule y21 y22 y23 y24 y25 n win loss invalid net only stress delay trim years low delta deltaLow perDay'.split())
s['pass']=s.iloc[:,1:6].apply(lambda c:c.between(50,125)).all(axis=1)&(s.years>=4)&(s[['stress','delay','trim','low','deltaLow']]>0).all(axis=1)
print(s.round(2).to_string(index=False))
s.to_csv(R/'scores.csv',index=False);pd.concat(ann).to_csv(R/'annual.csv');pd.concat(trades).to_csv(R/'trades.csv',index=False);daily.to_csv(R/'daily.csv')
rows=[]
for name,t in [('pnet120','net120'),('scaled','net120'),('pwin','win'),('pinvalid','invalid'),('ploss','loss')]:
 for k in [name,'cal'+name]:
  a=p[k];b=p[t];top=a>=a.quantile(.90)
  rows.append([k,a.mean(),b.mean(),((a-b)**2).mean(),r2_score(b,a) if t=='net120' else roc_auc_score(b,a),top.sum(),a[top].mean(),b[top].mean()])
r=pd.DataFrame(rows,columns='key pred actual mse score top predTop realTop'.split());r.to_csv(R/'metrics.csv',index=False);print(r.round(3).to_string(index=False))
print('risk',roc_auc_score(p.loss,p.riskScore),roc_auc_score(p.invalid,p.riskScore),'interval',p.net120.between(p.q10,p.q90).mean())
p.groupby(pd.cut(p.riskScore,[-1,.25,.5,.75,1]),observed=True)[['loss','win','invalid','net120']].mean().to_csv(R/'bands.csv')
