import pandas as pd
from pathlib import Path
O=Path(__file__).resolve().parent
d=pd.read_csv(O/'signals.csv')
idx=[]
for n,g in d.groupby('hours'):
 nextD=0
 for i,T in zip(g.index,g.D):
  if T>=nextD:
   idx.append(i);nextD=T+3600000*n+300000
d=d.loc[idx]
g=pd.concat([pd.read_csv(p).query("sc=='main' and rule==1") for p in sorted(O.glob('20??-??.csv'))[:60]]).merge(d,on=['hours','D'])
print(g.groupby('hours').net.agg(['size','sum','mean']))
print(g[(g.z>=.05)&(g.wick>=1/3)&g.valid&(g.space>=3)].groupby('hours').net.agg(['size','sum','mean']))
print(g.groupby(pd.cut(g.space,[-100,0,1,3,5,1000]),observed=True).net.agg(['size','mean']))
