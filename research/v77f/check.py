from pathlib import Path
import sys,numpy as np,pandas as pd
O=Path(__file__).resolve().parent;P=O.parent
sys.path.insert(0,str(P/'factor_deep3'))
from guard import guard
guard()
def read(k):return pd.read_csv(O/(k+'.csv'))
a=read('trades');s=read('summary');y=read('annual')
u=read('signals');f=read('first')
assert len(u)==128215 and f.year.between(2016,2025).all()
assert (f.groupby('hours').D.diff().fillna(1e12)>=f.hours*3600000+300000).all()
assert np.allclose(a.net,a.side*(a.close-a.price)-a.fee)
g=a.groupby(['hours','D','sc'])
assert g.size().eq(5).all() and g.entry.nunique().eq(1).all() and g.price.nunique().eq(1).all()
assert (a.low<=a.net+1e-6).all() and (a.high>=a.net-1e-6).all()
cols=['hours','sc','rule','tag']
tot=y.groupby(cols)[['n','net']].sum().sort_index()
assert np.allclose(tot,s.set_index(cols).sort_index()[['n','net']])
for (h,sc,k),x in a.groupby(cols[:3]):
 row=s[(s.hours==h)&(s.sc==sc)&(s.rule==k)&(s.tag=='base')].iloc[0]
 top=bal=100000;dd=0
 for r in x.itertuples():
  dd=max(dd,r.dd,top-bal-r.low)
  top=max(top,bal+r.high)
  bal+=r.side*(r.close-r.price)-r.fee
 assert abs(dd-row.dd)<1e-6 and abs(bal-1e5-row.net)<1e-6
for (j,h),x in read('curves').groupby(['joint','hours']):
 row=s[(s.hours==h)&(s.sc=='main')&(s.rule==1)&(s.tag==['base','joint'][j])].iloc[0]
 assert np.isclose(x.nav.iloc[-1]-1e5,row.net) and np.allclose(1e5+x.net.cumsum(),x.nav)
assert np.allclose(s.gross-s.fees-s.spread,s.net)
r=s.pivot(index=['hours','tag','rule'],columns='sc',values='net')
print('positive', (r>0).sum(), 'all',sum((r>0).all(axis=1)))
print('main top',r.nlargest(6,'main').round(2))
print('windows',f.groupby('hours').size())
print('checks',len(a),len(s),len(f))
