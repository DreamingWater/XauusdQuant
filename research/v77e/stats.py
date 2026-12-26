from pathlib import Path
import pandas as pd,numpy as np,sys
O=Path(__file__).resolve().parent;P=O.parent
sys.path.insert(0,str(P/'factor_deep3'))
from guard import guard
guard()
paths=sorted(O.glob('20??-??.csv'))
assert len(paths)==120
d=pd.concat([df for x in paths if len(df:=pd.read_csv(x))],ignore_index=True).sort_values(['decision','uid'])
assert len(d)==2734*6 and not d.duplicated(['uid','direction','sc']).any()
assert d.day.str[:4].astype(int).between(2016,2025).all()
assert (d.entry>d.decision).all() and (d.exit>d.entry).all()
assert np.allclose(d.net,(d.sell-d.buy)*d.oz*d.side*d.direction-d.fee)
d['year']=d.day.str[:4].astype(int)
d['slot']=pd.to_datetime(d.touch,unit='ms').dt.hour
d['trade']=d.side*d.direction
d['multi']=d.periods>=3
d['covered']=d.L.notna()&d.B.notna()
d['agree']=d.covered&(d.L!=1+d.trade)&(d.B!=1+d.trade)
d['strict']=d.covered&(d.L==1)&(d.B==1)
d.rename(columns={'buy':'entryPrice','sell':'exitPrice'}).to_csv(O/'universe.csv',index=False)
rng=np.random.default_rng(777)
stats=[];frames=[];annual=[];pairs=[]
for sc,q in d[d.ok].groupby('sc'):
 for k,mask in enumerate([(q.side==1)&q.fade,(q.side==-1)&q.fade,q.br,q.box]):
  pool=q[q.direction.eq(-1 if k==2 else 1)]
  z=pool[mask.loc[pool.index]]
  if sc=='main':
   for r in z.itertuples():
    h=pool[(pool.year==r.year)&(pool.slot==r.slot)&(pool.side==r.side)&~mask.loc[pool.index]]
    if len(h):
     a=h.loc[(h.atr-r.atr).abs().idxmin()]
     pairs.append([k,r.uid,a.uid,r.net,a.net,r.net-a.net])
  for name,f in [('all',z),('multi',z[z.multi]),('covered',z[z.covered]),('model',z[z.strict if k==3 else z.agree]),('joint',z[z.multi&(z.strict if k==3 else z.agree)])]:
   last=0;ids=[]
   for r in f.itertuples():
    if r.decision>last:ids.append(r.Index);last=r.exit
   x=f.loc[ids].copy()
   if not len(x):
    stats.append([sc,k,name,len(f),0]+[np.nan]*16);continue
   x['group']=name;x['kind']=k
   x['nav']=100000+x.net.cumsum()
   start=x.nav-x.net
   peak=np.maximum.accumulate(np.r_[100000,(start+x.high).values[:-1]])
   x['dd']=np.maximum(peak-start-x.low,x.localDD)
   assert (start+x.low>x.margin).all() and np.isclose(x.nav.iloc[-1],1e5+x.net.sum())
   frames.append(x)
   y=x.groupby('year').net.agg(['size','sum'])
   for yr,row in y.iterrows():annual.append([sc,k,name,yr,int(row['size']),row['sum']])
   g=x.groupby(pd.to_datetime(x.day).dt.to_period('W')).net.agg(['size','sum'])
   draw=rng.integers(len(g),size=(2000,len(g)))
   ci=np.quantile(g['sum'].values[draw].sum(1)/g['size'].values[draw].sum(1),[.025,.975])
   stats.append([sc,k,name,len(f),len(x),x.nav.iloc[-1],x.net.sum(),x.net.mean(),100*(x.net>0).mean(),x.dd.max(),x.floating.max(),x.net.min(),x.net.max(),(y['sum']>0).sum(),len(y),x.spread.sum(),x.fee.sum(),(x.net+x.spread+x.fee).sum(),*ci,len(g)])
s=pd.DataFrame(stats,columns='sc kind group signals n end net mean win dd floating worst best positive years spread fee gross lo hi weeks'.split())
s.to_csv(O/'summary.csv',index=False)
pd.concat(frames).rename(columns={'buy':'entryPrice','sell':'exitPrice'}).to_csv(O/'accounts.csv',index=False)
pd.DataFrame(annual,columns='sc kind group year n net'.split()).to_csv(O/'annual.csv',index=False)
pd.DataFrame(pairs,columns='kind uid control signal baseline diff'.split()).to_csv(O/'pairs.csv',index=False)
print(s.query("sc=='main'")[['kind','group','n','net','dd','positive']].round(2).to_string(index=False))

