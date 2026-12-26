from study import *
def verify():
 prev=pd.read_csv(P/'v78f/joined.csv')
 x=g.merge(prev[prev.key<0],on=['D','lag'],suffixes=('','_prev'))
 print('cross check',len(x))
 assert np.allclose(x.Smfe,x.mfe) and np.allclose(x.Smae,x.mae)
 assert (g['D']+g.end<1767225600000).all() and not g.duplicated(['D','lag']).any()
 assert g.year.between(2016,2025).all()
 for _,x in pd.read_csv(O/'curves.csv').groupby(['lag','plan','rule','group']):
  assert (x.D.values[1:]>=x.end.values[:-1]).all()
 m=bars();t=m.index.asi8//1000000
 v=m[['high','low','close']].values
 for r in f.sample(1200,random_state=7807).itertuples():
  i=t.searchsorted(r.D)
  assert t[i]==r.D and t[i+6]-t[i-24]==9000000
  assert np.isclose(r.up,(max(v[i+1:i+7,0])-v[i,2])/r.atr)
  assert np.isclose(r.dn,(v[i,2]-min(v[i+1:i+7,1]))/r.atr)
 pairs=pd.read_csv(O/'pairs.csv')
 for k,x in pairs.groupby('kind'):
  assert x.positive.is_unique and x.negative.is_unique
  assert (x.positive//86400000!=x.negative//86400000).all()
  assert (x.positive//14400000%6==x.negative//14400000%6).all()
  assert x.distance.max()<=1.5
 for y in [2021,2022,2023]:
  x=b[b.year==y]
  print(y,len(x),x.state.value_counts().to_dict())
 print('diagnostics')
 for rule in rules:
  x=b[b[rule]!=0].copy();x['p']=side(x,rule,'net')
  print(rule,x.groupby('year').p.mean().round(3).tolist(),x.groupby('phase').p.mean().round(3).tolist(),x[x.hv].groupby('year').p.mean().round(3).tolist())
  for sub in [x,x[x.hv]]:
   u=sub.groupby(sub.utc.str[:7]).p.agg(['size','sum']).reindex(pd.period_range('2016-01','2025-12',freq='M').astype(str),fill_value=0)
   w=np.random.default_rng(78).multinomial(120,[1/120]*120,size=3000)
   print(np.quantile((w@u['sum'])/(w@u['size']),[.025,.975]),'trim3m',u['sum'].sum()-u['sum'].nlargest(3).sum())
 print(pd.crosstab(b[b.hv].state,b[b.hv].middle))
 guard()
if __name__=='__main__':verify()
