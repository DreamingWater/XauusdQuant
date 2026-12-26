import sys
from pathlib import Path
O=Path(__file__).resolve().parent;P=O.parent
sys.path.insert(0,str(P/'v77g'))
from current_guard import guard
import pandas as pd,numpy as np,base64
from PIL import Image,ImageDraw,ImageFont
guard()
def read(k):return pd.read_csv(O/(k+'.csv'))
def allfiles(pattern):
 files=sorted(O.glob(pattern+'20??-??.csv'));assert len(files)==120
 return pd.concat([pd.read_csv(k) for k in files],ignore_index=True)
p=allfiles('p');x=allfiles('')
old=pd.read_csv(P/'v77n/events.csv').query("kind=='hour' and rand==0").rename(columns={'side':'S'})
z=p[p.touch>0].merge(old,on=['snap','S'],validate='1:1')
assert len(z)==len(old)==(p.touch>0).sum()
assert (z.touch_x==z.touch_y).all() and (z.br==z.breach).all() and (z.back_x==z.back_y).all()
assert not x.duplicated(['snap','S','tag','delay']).any()
assert (x.entry>x.D+x.delay).all() and (x.exit>np.maximum(x.entry,x.E)+x.delay).all()
assert np.allclose(x.net,x.side*(x.close-x.price)-x.fee) and (x.net<=x.mfe+1e-9).all() and (x.net>=x.mae-1e-9).all()
x['year']=pd.to_datetime(x.snap,unit='ms').dt.year
assert x.year.between(2016,2025).all()
x['paid']=x.net+x.fee
p.to_csv(O/'paths.csv',index=False)
q=x[x.delay==1000].copy()
q['late']=q.entry>=q.E
q['stale']=q.lag>5000
q['win']=q.net>0
q.groupby(['tag','state']).agg(n=('net','size'),gross=('gross','mean'),paid=('paid','mean'),net=('net','mean'),win=('win','mean'),late=('late','mean'),mfe=('mfe','mean'),mae=('mae','mean')).to_csv(O/'split.csv')
q.groupby('tag').agg(n=('net','size'),late=('late','sum'),stale=('stale','sum'),gross=('gross','mean'),paid=('paid','mean'),net=('net','mean'),mfe=('mfe','mean'),mae=('mae','mean')).to_csv(O/'signals.csv')
fake=p[p.state=='fake']
print(p.state.value_counts(),fake[['pre','push','recover','post','trough','seconds']].agg(['mean','median']))
print(read('split').query("tag in ['approach','push','recover','early','bounce','post30']").round(3).to_string(index=False))
rng=np.random.default_rng(770)
def ci(t,val):
 w=pd.DataFrame(dict(week=t.snap.values//604800000,v=np.asarray(val))).groupby('week').v.agg(['size','sum'])
 i=rng.integers(len(w),size=(2000,len(w)))
 return np.quantile(w['sum'].values[i].sum(1)/w['size'].values[i].sum(1),[.025,.975])
def take(t):
 ids=[];last=0
 for i,d,e in zip(t.index,t.D,t.exit):
  if d>last:ids.append(i);last=e
 return t.loc[ids].copy()
nav=[];out=[]
for (tag,delay),t in x.sort_values(['D','S']).groupby(['tag','delay']):
 a=take(t);a['nav']=100000+a.net.cumsum();a['dd']=a.nav.cummax().clip(lower=100000)-a.nav
 assert (a.D.iloc[1:].values>a.exit.values[:-1]).all()
 nav.append(a)
 out.append([tag,delay,len(a),a.gross.mean(),a.paid.mean(),a.net.mean(),a.net.sum(),(a.net>0).mean()*100,a.dd.max(),(a.groupby('year').net.sum()>0).sum(),take(t[t.lag<=5000]).net.mean(),*ci(a,a.net)])
s=pd.DataFrame(out,columns='tag delay n gross paid avg net win dd years fresh lo hi'.split())
s.to_csv(O/'summary.csv',index=False)
a=pd.concat(nav)
a.to_csv(O/'nav.csv',index=False)
a.groupby(['tag','delay','year']).net.agg(['size','sum']).to_csv(O/'annual.csv')
print(s[s.delay==1000].round(3).to_string(index=False))
for k,tag in [('hour','wait'),('hourNow','post30')]:
 g=q[(q.tag==tag)&(q.lag<=5000)].merge(old[['snap','S','ok']],on=['snap','S'])
 if tag=='wait':g=g[g.ok]
 g=take(g.sort_values(['D','S']))
 h=pd.read_csv(P/'v77n/summary.csv').query('tag==@k and delay==1000').iloc[0]
 print(k,len(g),g.net.sum(),h.net)
 assert len(g)==h.n and np.isclose(g.net.sum(),h.net)
pair=[]
for i,j in [('pierce','post30'),('bounce','post30'),('post30','wait'),('recover','post30')]:
 g=q[q.tag==i].merge(q[q.tag==j],on=['snap','S'])
 diff=g.net_x-g.net_y
 pair.append([i,j,len(g),g.net_x.mean(),g.net_y.mean(),diff.mean(),*ci(g,diff)])
pd.DataFrame(pair,columns='first other n left right diff lo hi'.split()).to_csv(O/'paired.csv',index=False)
guard()
# Only information available by the time of breach
b=q[q.tag.isin(['pierce','recover'])].merge(p,on=['snap','S','state'])
b['fast']=(b.br-b.touch)<=60000
b['cost']=b.gross-b.paid
b['dir']=np.where(b.S==1,'support','resistance')
b.groupby(['tag','fast','dir']).agg(n=('net','size'),p=('back',lambda v:(v>0).mean()),gross=('gross','mean'),net=('net','mean'),mfe=('mfe','mean'),mae=('mae','mean')).to_csv(O/'filters.csv')
q[q.tag=='recover'].groupby(['state','late']).agg(n=('net','size'),avg=('net','mean'),gross=('gross','mean')).to_csv(O/'timing.csv')
