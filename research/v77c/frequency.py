from pathlib import Path
import pandas as pd,numpy as np,hashlib,sys
R=Path(__file__).resolve().parent
sys.path.insert(0,str(R.parent/'factor_deep3'))
from guard import guard
guard()
assert pd.Timestamp.now(tz='UTC')<pd.Timestamp('2026-12-19 21:30Z')
assert hashlib.sha256((R/'candidate.csv').read_bytes()).hexdigest()=='0e4102a45e7c5776e6d94028fff3344568b7d95655b9fb2cf6b00f345620141b'
a=pd.read_csv(R/'audit.csv')
v=pd.read_csv(R.parent/'v77/out.csv',low_memory=False)
assert v.year.between(2016,2025).all()
v['uid']=v.index
v=v[(v.method=='V3')&(v.year>=2021)]
m=v[v.trade]
print('M5',m.groupby('side').net.agg(['size','mean']))
m.groupby(['year','side']).net.agg(['size','mean','median']).to_csv(R/'m5base.csv',mode='x')
p=pd.concat([pd.read_csv(R/f'exit-{y}-{i:02}.csv') for y in range(2021,2026) for i in range(1,13)])
a=a.merge(p[p.rule=='T60'][['uid','h','entered','exited']],on=['uid','h'],validate='1:1')
a['date']=a.time.str[:10]
d=pd.read_csv(R.parent/'v76/states.csv',usecols=['year','time'])
assert d.year.between(2016,2025).all()
d['date']=d.time.str[:10]
assert set(a.date)<=set(d.date)
rows=[]
for h in (0,60,300):
 for y in range(2021,2026):
  days=d[d.year==y].date.unique()
  for k in ['all','lrBuySell','gbBuySell']:
   z=a[(a.year==y)&(a.h==h)].sort_values(['entered','uid'])
   if k!='all':z=z[z[k]]
   counts=z.date.value_counts().reindex(days,fill_value=0)
   keep=[];end=-1
   for r in z.itertuples():
    if r.entered>end:keep.append(r.result);end=r.exited
   rows.append([y,h,k,len(days),len(z),sum(z.side==1),sum(z.side==-1),sum(counts==0),sum(counts==1),sum(counts>=2),counts.max(),counts.mean(),len(z)-len(keep),z.result.mean(),pd.Series(keep,dtype=float).mean()])
s=pd.DataFrame(rows,columns='year h model observedDays n buys sells zero one multi max daily overlaps net sequentialNet'.split())
s.to_csv(R/'frequency.csv',index=False,mode='x')
print(s[s.h==60].groupby('model')[['observedDays','n','zero','multi','overlaps']].sum())
u=a.query('h==60 and side==1')
print('paired M5',u[u.trade][['result','net']].mean(),sum(u.trade))
print('year extremes')
print(u.loc[u.groupby('year').result.idxmin(),['uid','time','result']])
