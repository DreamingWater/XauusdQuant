"""Read-only reproduction from the frozen archive. Python 3.10+ and pandas/numpy."""
from pathlib import Path
import pandas as pd,numpy as np,hashlib
R=Path(__file__).resolve().parent
def read(name):return pd.read_csv(R/(name+'.csv'))
def yearly(k):return pd.concat([read(f'{k}-{y}-{m:02}') for y in range(2021,2026) for m in range(1,13)],ignore_index=True)
assert hashlib.sha256((R/'candidate.csv').read_bytes()).hexdigest()=='0e4102a45e7c5776e6d94028fff3344568b7d95655b9fb2cf6b00f345620141b'
a=read('candidate')
d=read('audit')
pd.testing.assert_frame_equal(a,d[a.columns])
assert len(a)==4746 and not a.duplicated(['uid','h']).any()
assert a.year.between(2021,2025).all() and a.groupby('uid').h.nunique().eq(3).all()
x=yearly('exit')
assert len(x)==42714 and not x.duplicated(['uid','h','rule']).any()
st=yearly('stress')
assert len(st)==len(a)*3
b=x.merge(a,on=['uid','h'],validate='m:1').merge(st.query('delay==1000')[['uid','h','net3','fillMs']],on=['uid','h'],validate='m:1')
assert len(b)==len(x) and b.exited.gt(b.entered).all()
assert np.array_equal(b.decision+b.fillMs,b.entered)
assert np.allclose(b.net[b.rule=='T60'],b.net3[b.rule=='T60'])
assert ((b.net+3)*b.side*(b.exitpx-b.entrypx)>=-1e-9).all()
rows=[]
for key,filter_ in [('all',b),('gb',b[b.gbBuySell]),('lr',b[b.lrBuySell])]:
 for (h,side,rule),g in filter_.groupby(['h','side','rule']):
  rows.append([key,h,side,rule,len(g),g.net.mean(),g.net.median(),(g.net>0).mean(),g.net.min(),g.net.max(),(g.net-g.net3).mean()])
t=pd.DataFrame(rows,columns='model h side rule n avg median win worst best delta'.split())
def compare(u,v,idx):
 u=u.set_index(idx).sort_index()
 v=v.set_index(idx).sort_index()
 assert u.index.equals(v.index) and np.allclose(u,v[u.columns],atol=1e-8,equal_nan=True)
compare(t,read('exitStats'),['model','h','side','rule'])
assert len(t)==162
out=[]
for (h,side,delay),g in st.merge(a,on=['uid','h'],validate='m:1').groupby(['h','side','delay']):
 for k,u in [('all',g),('lr',g[g.lrBuySell]),('gb',g[g.gbBuySell])]:
  assert np.allclose(u.mid-u.spreadBp-3,u.net3)
  out.append([k,h,side,delay,len(u),u.net3.mean(),u.reverse3.mean(),u.spreadBp.mean(),(u.net3-.5*u.spreadBp).mean()])
compare(pd.DataFrame(out,columns='group h side delay n net3 reverse3 spreadBp wide'.split()),read('scenario'),['group','h','side','delay'])
print('Verified 4746 decisions, 42714 exits, 162 summaries and 54 cost groups.')
print(t.query("model=='all' and h==60 and side==1").round(3).to_string(index=False))
