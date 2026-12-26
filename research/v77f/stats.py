import sys
from pathlib import Path
import numpy as np,pandas as pd
O=Path(__file__).resolve().parent;P=O.parent
sys.path.insert(0,str(P/'factor_deep3'))
from guard import guard
guard()
d=pd.read_csv(O/'signals.csv')
keys=['hours','D']
assert not d.duplicated(keys).any()
idx=[]
for n,g in d.groupby('hours'):
 nextD=0
 for i,T in zip(g.index,g.D):
  if T>=nextD:
   idx.append(i);nextD=T+3600000*n+300000
d=d.loc[idx].copy()
d['year']=d.month.str[:4].astype(int)
d['week']=pd.to_datetime(d.D,unit='ms').dt.to_period('W').astype(str)
d.to_csv(O/'first.csv',index=False)
paths=sorted(O.glob('20??-??.csv'))
assert len(paths)==120
parts=[]
for path in paths:
 x=pd.read_csv(path)
 parts.append(x.merge(d[d.month==path.stem],on=keys,validate='m:1'))
a=pd.concat(parts,ignore_index=True)
assert not a.duplicated(keys+['sc','rule']).any()
assert np.allclose(a.side*(a.close-a.price)-a.fee,a.net)
assert (a.entry>a.D+np.where(a.sc=='stress',3000,1000)).all() and (a.exit>a.entry).all()
a.to_csv(O/'trades.csv',index=False)
rows=[];annual=[];rng=np.random.default_rng(7706)
for (n,sc,k),g in a.groupby(['hours','sc','rule']):
 assert (g.D.values[1:]>g.exit.values[:-1]).all()
 rec=g.z>=.05;fake=(g.ext<0)&rec;wick=rec&(g.wick>=1/3)
 masks=dict(base=g.z.notna(),back=rec,fake=fake,broken=g.z<0,strong=g.valid,wick=wick,space=g.space>=3,joint=wick&g.valid&(g.space>=3),tight=rec&(g.space<1),medium=rec&g.space.between(1,3,inclusive='left'),wide=rec&(g.space>=3))
 for key,mask in masks.items():
  x=g[mask]
  if not len(x):continue
  net=x.net.values;before=np.r_[0,net.cumsum()[:-1]]
  peak=np.maximum.accumulate(np.r_[0,(before+x.high.values)[:-1]])
  dd=np.maximum(x.dd,peak-before-x.low).max()
  y=x.groupby('year').net.agg(['size','sum'])
  for yr,v in y.iterrows():annual.append([n,sc,k,key,yr,int(v['size']),v['sum']])
  lo=hi=np.nan
  if sc=='main' and k==1:
   w=x.groupby('week').net.agg(['size','sum'])
   ix=rng.integers(len(w),size=(1500,len(w)))
   lo,hi=np.quantile(w['sum'].values[ix].sum(1)/w['size'].values[ix].sum(1),[.025,.975])
  rows.append([n,sc,k,key,len(x),net.sum(),net.mean(),(net>0).mean()*100,dd,x.floating.max(),x.spread.sum(),x.fee.sum(),(net+x.fee+x.spread).sum(),(y['sum']>0).sum(),len(y),net[x.year<=2020].sum(),net[x.year.between(2021,2023)].sum(),net[x.year>=2024].sum(),lo,hi,(x.reason==2).mean()*100,net.min()])
s=pd.DataFrame(rows,columns='hours sc rule tag n net avg win dd floating spread fees gross positive years early middle late lo hi target worst'.split())
s.to_csv(O/'summary.csv',index=False)
pd.DataFrame(annual,columns='hours sc rule tag year n net'.split()).to_csv(O/'annual.csv',index=False)
print(len(d),len(a),len(s))
print(s.query("sc=='main' and rule==1 and tag in ['base','joint','fake','space']")[['hours','tag','n','net','avg','dd','gross','positive','lo','hi']].round(3).to_string(index=False))
s0=a[a.rule==1].copy()
s0['same']=s0.groupby(keys).D.transform('size')==3
s0['joint']=(s0.z>=.05)&(s0.wick>=1/3)&s0.valid&(s0.space>=3)
common=[]
for tag,g in [('base',s0),('joint',s0[s0.joint])]:
 for (n,sc),x in g[g.same].groupby(['hours','sc']):
  common.append([tag,n,sc,len(x),x.net.sum(),x.net.mean(),(x.net+x.fee+x.spread).mean()])
pd.DataFrame(common,columns='tag hours sc n net avg midAvg'.split()).to_csv(O/'common.csv',index=False)
