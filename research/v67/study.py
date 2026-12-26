from pathlib import Path
import numpy as np,pandas as pd
from sklearn.metrics import roc_auc_score as auc,r2_score
R=Path(__file__).resolve().parent
d=pd.read_csv(R/'pred.csv',parse_dates=['time','waitTime']);d['date']=d.time.dt.strftime('%Y-%m-%d')
v=pd.read_parquet(R.parent/'v65/candidates.parquet')
freq=pd.DataFrame(index=sorted(v.date.unique()));freq['raw']=v[v.event.isin([1,5,7])].groupby('date').size();freq['first']=pd.read_csv(R/'labels.csv').time.str[:10].value_counts()
freq=freq.fillna(0);print(freq.agg(['sum','mean','max']));freq=freq.loc['2021':];print(freq.agg(['sum','mean','max']))
mn=pd.to_datetime(freq.index);month=(mn.year-2021)*12+mn.month-1
rng=np.random.default_rng(67);i=rng.integers(60,size=(20000,20));W=np.zeros((20000,60))
for k in range(3):np.add.at(W,(np.arange(len(i))[:,None],(i+k)%60),1)
def ci(y):
 m=W@np.bincount(month,weights=y.fillna(0),minlength=60);n=W@np.bincount(month,weights=y.notna(),minlength=60)
 return np.nanquantile(m/np.where(n>0,n,np.nan),[.025/3,1-.025/3]) if y.notna().any() else [np.nan]*2
names=['LR','LGB','XGB'];rules={'first':d.E>0,'wait':d.c30==1};metrics=[];seg=[]
for name in names:
 p=d.filter(regex='^'+name+'_').copy();p.columns=p.columns.str.split('_').str[-1]
 for k in p:
  a=d[k].notna();u=d.loc[a,k];b=p.loc[a,k];cls=u.nunique()==2
  metrics.append([name,k,len(u),u.mean(),b.mean(),auc(u,b) if cls else r2_score(u,b),((u-b)**2).mean() if cls else abs(u-b).mean(),u.corr(b,method='spearman')])
  for e in [1,5,7]:
   m=d.loc[a,'E']==e;seg.append([name,k,e,auc(u[m],b[m]) if cls else r2_score(u[m],b[m])])
 main=(p.net120>3)&(p.win>=.45)
 for key,m in [('main',main),('confirm',p.c30>=.65),('positive',p.net120>0),('strict',main&(p.c30>=.5)&(p.mfe>p.risk))]:rules[name+'_'+key]=m
met=pd.DataFrame(metrics,columns='model target n truth prediction score loss rank'.split());met.to_csv(R/'metrics.csv',index=False)
pd.DataFrame(seg,columns='model target event score'.split()).to_csv(R/'segment.csv',index=False)
print(met.pivot(index='target',columns='model',values='score').round(3))
rows=[];annual=[];trades=[]
for name,m in rules.items():
 t=d[m].copy()
 if name=='wait':t=t.sort_values(['waitTime','time'])
 t=t.drop_duplicates('date');t['strategy']=name;t['net']=t.waitNet if name=='wait' else t.net120
 trades.append(t);freq[name+'_count']=d[m].groupby('date').size().reindex(freq.index,fill_value=0)
 y=t.set_index('date').net.reindex(freq.index);n=y.dropna();freq[name+'_bp']=y
 if name=='first':base=y
 diff=(y.fillna(0)-base).dropna().reindex(y.index)
 by=t.groupby('year').net.agg(['size','mean','sum']).reindex(range(2021,2026));by['strategy']=name;annual.append(by)
 rows.append([name,m.sum(),len(n),(n>0).mean(),n.mean(),n.sum()/base.count(),n.mean()+3,n.mean()-3,t.delay.mean() if name!='wait' else np.nan,n.sort_values().iloc[:-5].mean(),sum(by['mean']>0),by['size'].fillna(0).min(),*ci(y),diff.mean(),*ci(diff)])
s=pd.DataFrame(rows,columns='strategy hits n win net perDay only stress delay trim years minYear low high delta diffLow diffHigh'.split())
s['pass']=(s.n>=100)&(s.minYear>=10)&(s.years>=4)&(s[['stress','delay','trim','low','diffLow']]>0).all(axis=1)&s.strategy.str.endswith('_main')
print(s[['strategy','hits','n','net','years','delta']].round(2).to_string(index=False))
s.to_csv(R/'scores.csv',index=False);pd.concat(annual).to_csv(R/'annual.csv');pd.concat(trades).to_csv(R/'trades.csv',index=False);freq.to_csv(R/'daily.csv',index_label='date')
