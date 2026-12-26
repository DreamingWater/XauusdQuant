from stats_f import *
prev=pd.read_csv(P/'v78e/out.csv')
for lag,y in d[d.key>0].groupby('lag'):
 x=prev[(prev.lag if 'lag' in prev else prev.delay)==lag]
 x=x[(x.draw==0)&(x.mult==1)].set_index('key')
 assert set(g[g.key>0].key)&set(x.index)==set(y.key)
 assert np.allclose(x.net.loc[y.key],y.net)
for r in v.itertuples():
 with np.load(P/f'v78d/{r.key}.npz') as p:t=p['t'];b=p['b'];h=p['h']
 p0=t.searchsorted(1000);entry=b[p0]*.001
 a=(entry-h[p0:t.searchsorted(1800000)]*.001-entry*.0003)/r.atr
 hits=np.where(a>=3)[0];stops=np.where(a<=-1)[0]
 assert bool(len(hits))==r.fast
 assert bool(len(hits) and (not len(stops) or hits[0]<stops[0]))==r.clean
 assert abs(entry-h[t.searchsorted(3601000)]*.001-entry*.0003-r.net)<1e-7
assert v.D.diff().dropna().min()>7200000
a=pd.read_csv(O/'curves.csv')
for _,x in a.groupby(['lag','set','mode']):
 assert np.allclose(100000+x.pnl.cumsum(),x.cash) and all(x.D.values[1:]>=x.end.values[:-1])
print('check',len(v))
rng=np.random.default_rng(7806)
rows=[]
for tag,t in [('all',v),('middle',v[v.yr=='middle'])]:
 months=pd.period_range('2021-01' if tag=='middle' else '2016-01','2023-12' if tag=='middle' else '2025-12',freq='M').astype(str)
 weights=rng.multinomial(len(months),np.ones(len(months))/len(months),size=5000)
 def calc(t,z):
  x=t.groupby('month')[z].agg(['sum','size']).reindex(months,fill_value=0)
  return (weights@x['sum'])/(weights@x['size'])
 print(tag,np.quantile(calc(t,'net'),[.025,.975]))
 print('nonoverlap',t.groupby('event').size() if 'event' in t else '')
print('dup',summary(s[s['first']==False]))
print('cluster',s.groupby('cluster').size().value_counts())
print('ex3',v.net.sum()-v.net.nlargest(3).sum(),summary(v[v.year<2024]))
print('annual atr','median',v.atr.median(),s[s['first']==False].net.nlargest(4))
for col in ['net','fast','clean']:
 print('grid',col,u[u.hv].groupby('state')[col].mean())
print('rapid',v.groupby('fast').net.agg(['mean','size','sum']))
print('2023',v[v.year==2023].groupby('fast').net.sum())
print('exday',v.groupby('date').net.sum().nlargest(3))
print('signal absent',g[(g.key>0)&~g.key.isin(s.key)][['key','date','first']])
guard()
