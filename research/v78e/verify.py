from analysis_e import *
d0=pd.read_csv(P/'v78d/runs.csv')
for delay,label in [(1000,'base'),(3000,'stress')]:
 x=d0[(d0.scenario==label)&(d0.H==60)&(d0['mode']=='time')].set_index('key')
 y=z[(z.delay==delay)&(z.draw==0)&(z.mult==1)].set_index('key')
 assert set(y.index)==set(x.index)
 assert np.allclose(x.pnl,y.net.reindex(x.index),atol=1e-6)
 print(label,len(x))
assert not q.D.isin(a.D).any()
for col in ['vol','cost']:
 ratio=q[col]/q.key.map(b[col]);assert ratio.between(.799999,1.250001).all()
assert (q.D//3600000%24==q.key.map(b.D)//3600000%24).all()
assert not (q.D//86400000==q.key.map(b.D)//86400000).any()
print('signal',len(b),len(q),b.net.gt(0).sum())
for h in [b,pair(3000)[0],pair(prior=True)[0]]:
 for name,v in [('E7',h[h.event==7]),('cheapshort',h[h.cheap&(h.side==-1)]),('focus',h[h.focus])]:
  print(name,len(v),np.round([v.net.mean(),v.delta.mean(),v[v.year<2025].net.mean(),v.net.median(),v.net.sum()-v.net.nlargest(3).sum(),(v.groupby('year').net.mean()>0).sum(),v.bracket.mean(),v.goal.mean(),v.stop.mean()],3))
r=b[b.event==7].groupby('year').agg({'net':['size','mean'],'delta':'mean'});print(r)
print('immediate',sum(b.cost>=1),sum((b.cost>=1)&(b.hit==-1)))
print('R',b[['na','c_na','ba','c_ba']].mean())
print(b[b.focus][['net','c_net']].round(2))
print('all',len(d),len(z))
