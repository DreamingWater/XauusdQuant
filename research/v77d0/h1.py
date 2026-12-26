from pipeline import *
import inspect
guard();choose(True)
src=inspect.getsource(ev.resonance)
src=src.replace("  b=pd.read_parquet(R/f'map-{key}","  start=max(0,f.index.searchsorted(d.time.min())-1);end=f.index.searchsorted(d.time.max(),'right')\n  b=pd.read_parquet(R/f'map-{key}")
src=src.replace("columns=['j','side','low'","filters=[('j','>=',start),('j','<',end)],columns=['j','side','low'")
ns=vars(ev).copy();exec(src,ns)
df=pd.read_parquet(R/'exact/out-H1.parquet')
parts=[]
for y in range(2016,2026):
 d=df[(df.year==y)&df.uniqueHit&df.method.isin(['near','random'])].copy()
 prior=d.votes.copy()
 ns['resonance']('H1',d)
 assert (prior[d.method=='near']==d.votes[d.method=='near']).all()
 parts.append(d[d.available==4])
g=pd.concat(parts)
g['width']=(g.near-g.far).abs()/g.atr
g['wb']=np.floor(g.width*10+1e-6).clip(upper=10)
g['db']=np.floor(g.edge*4).clip(upper=12)
g['test']=g.votes>=2
g['bounce']=g.result==1
g['breakout']=g.result==-1
g['period']=np.where(g.year<2021,'early','late')
g['ym']=g.time.dt.month+12*(g.year%5)-1
rng=np.random.default_rng(770)
out=[]
for (method,period),q in g.groupby(['method','period'],observed=True):
 for filterName,dd in [('all',q),('continuous',q[q.continuous]),('support',q[q.side==1]),('resistance',q[q.side==-1])]:
  for useWidth in [0,1]:
   strata=['year','side','db']+(['wb'] if useWidth else [])
   size=dd.groupby(strata+['test'],observed=True).size().unstack('test').dropna()
   wt=size.min(axis=1)
   for v in [False,True]:
    pass
   vals=[]
   for v in [False,True]:
    t=dd[dd.test==v].join((wt/size[v]).rename('w'),on=strata).dropna(subset=['w'])
    u=t[['bounce','breakout','move','width']].mul(t.w,axis=0);u['n']=t.w
    vals.append(u.groupby(t.ym).sum().reindex(range(60),fill_value=0).to_numpy())
   def rates(a):
    v=a.sum(axis=0);return v[:4]/v[-1]
   p0,p1=map(rates,vals)
   idx=rng.integers(60,size=(5000,60))
   def boot(a):
    v=a[idx].sum(axis=1);return v[:,0]/v[:,-1]
   out.append([method,period,filterName,useWidth,wt.sum(),p0[0],p1[0],*(p1-p0),*np.quantile(boot(vals[1])-boot(vals[0]),[.025,.975])])
a=pd.DataFrame(out,columns='method period subset widthMatch weight rateLow rateHigh bounceDiff breakDiff moveDiff widthDiff low high'.split())
a.to_csv(R/'h1check.csv',index=False)
print(a.query("subset=='all'").round(4).to_string(index=False))
