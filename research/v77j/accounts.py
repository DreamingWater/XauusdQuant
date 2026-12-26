from pathlib import Path
import pandas as pd,numpy as np,sys
O=Path(__file__).resolve().parent
sys.path.insert(0,str(O.parent/'v77g'))
from current_guard import guard
guard()
def read(k):return pd.read_csv(O/(k+'.csv'))
x=read('predictions')
lab=read('labels')
scores=read('metrics')
rows=[];nav=[];ann=[];cal=[]
rng=np.random.default_rng(77)
for h,g in x.groupby('h'):
 for target,label,end in [('fixed','timed','leave'),('stop','bracket','end')]:
  z=g[['uid','h','linear'+target,'trees'+target]].merge(lab,on=['uid','h'],validate='1:m').sort_values(['decision','uid'])
  for name in ['all','linear','trees','both']:
   mask=z.uid.notna()
   for m in ['linear','trees']:
    if name in [m,'both']:mask&=z[m+target]>0
   for delay in [1000,3000]:
    f=z[mask&(z.delay==delay)]
    last=0;ids=[]
    for j,row in f.iterrows():
     if row.decision>last:ids.append(j);last=row[end]
    a=f.loc[ids].copy()
    a['exit']=a[end];a['pnl']=a[label]
    assert (a.decision.values[1:]>a.exit.values[:-1]).all()
    a['nav']=100000+a.pnl.cumsum()
    a['dd']=np.maximum.accumulate(np.r_[100000,a.nav])[1:]-a.nav
    a['model']=name;a['target']=target
    nav.append(a)
    y=a.groupby('year').pnl.agg(['size','sum'])
    for year,b in y.iterrows():ann.append([h,target,name,delay,year,int(b['size']),b['sum']])
    lo=hi=np.nan
    if len(a):
     w=a.groupby(pd.to_datetime(a.decision,unit='ms').dt.to_period('W')).pnl.agg(['size','sum'])
     ix=rng.integers(len(w),size=(2000,len(w)))
     lo,hi=np.quantile(w['sum'].values[ix].sum(1)/w['size'].values[ix].sum(1),[.025,.975])
    rows.append([h,target,name,delay,len(f),len(a),a.pnl.sum(),a.pnl.mean(),a.dd.max(),(a.pnl>0).mean()*100,(y['sum']>0).sum(),len(y),a.pnl[a.year<2024].sum(),a.pnl[a.year>=2024].sum(),lo,hi])
  for name in ['linear','trees']:
   p=g[name+target]*g.atr
   for k,sel in [('positive',p>0),('negative',p<=0)]:
    cal.append([h,target,name,k,sel.sum(),p[sel].mean(),g[label][sel].mean()])
for name,content,cols in [('accounts',rows,'h target model delay candidates n net avg dd win positive years early late lo hi'),('annual',ann,'h target model delay year n net'),('calibration',cal,'h target model sign n prediction actual')]:
 pd.DataFrame(content,columns=cols.split()).to_csv(O/(name+'.csv'),index=False)
pd.concat(nav).to_csv(O/'nav.csv',index=False)
r=[]
for (h,k),s in scores.groupby(['h','target']):
 v=s.pivot(index='year',columns='model',values='loss')
 for name in ['linear','trees']:
  z=s[s.model==name].set_index('year')
  r.append([h,k,name,100*(1-v.loc[0,name]/v.loc[0,'prior']),sum(v.loc[2020:,name]<v.loc[2020:,'prior']),z.loc[0,'rank'],z.loc[2020:,'rank'].mean(),z.loc[0,'aux'],z.loc[0,'hits']])
m=pd.DataFrame(r,columns='h target model gain years rank byyear aux hits'.split())
m.to_csv(O/'comparison.csv',index=False)
print(m.query("model=='trees'").round(3).to_string(index=False))
print(read('accounts').query("delay==1000")[['h','target','model','n','net','avg','positive']].round(2).to_string(index=False))
guard()
