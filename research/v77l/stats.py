from pathlib import Path
import sys,pandas as pd,numpy as np
O=Path(__file__).resolve().parent;P=O.parent
sys.path.insert(0,str(P/'v77g'))
from current_guard import guard
guard()
q=pd.read_csv(P/'v77k/signals.csv').query('delay==1000').sort_values(['decision','uid'])
assert q.year.between(2016,2025).all() and len(q)==2703*3
old=pd.read_csv(P/'v77k/nav.csv').query("delay==1000 and tag=='joint'")
def pick(g):
 ids=[];last=0
 for r in g.sort_values(['decision','uid']).itertuples():
  if r.decision>last:ids.append(r.Index);last=r.exit
 return g.loc[ids].copy()
rng=np.random.default_rng(77)
def ci(g,val):
 z=pd.DataFrame({'v':val,'w':pd.to_datetime(g.day).dt.to_period('W')}).groupby('w').v.agg(['sum','size'])
 ix=rng.integers(len(z),size=(3000,len(z)))
 return np.quantile(z['sum'].values[ix].sum(1)/z['size'].values[ix].sum(1),[.025,.975])
stats=[];nav=[];years=[];costs=[];groups=[];matches=[]
for h,g in q.groupby('h'):
 a=g[g.year>=2021];joint=a[a.cheap&a.risk]
 z=pick(joint)
 assert set(z.uid)==set(old[old.h==h].uid)
 other=a[a.cheap&~a.risk].copy()
 for r in joint.itertuples():
  c=other[(other.year==r.year)&(other.side==r.side)&(other.slot==r.slot)]
  if not len(c):continue
  dist=abs(np.log(c.atr/r.atr))/.3+abs(c.friction-r.friction)/.05
  if dist.min()<=1:
   s=c.loc[dist.idxmin()]
   other=other.drop(s.name)
   matches.append([h,r.uid,s.uid,r.day,r.net,s.net,r.net-s.net,r.bad*r.atr,s.bad*s.atr])
 for tag,f in [('ten',g),('tenLow',g[g.cheap]),('all',a),('low',a[a.cheap]),('risk',a[a.risk]),('joint',joint),('short',joint[joint.side==-1]),('long',joint[joint.side==1])]:
  x=pick(f)
  for size in (['one','atr','dollar'] if tag in ['joint','short','long'] else ['one']):
   t=x.copy()
   t['qty']=1. if size=='one' else np.minimum(1,3/(t.atr*(1 if size=='atr' else t.treesbad)+t.fee))
   t['tag']=tag;t['sizeRule']=size
   t['zero']=(t.gross-t.half)*t.qty;t['bp']=t.mid*.0001*t.qty
   t['profit']=t.zero-3*t.bp;t['nav']=100000+t.profit.cumsum()
   t['draw']=np.maximum.accumulate(np.r_[1e5,t.nav])[1:]-t.nav
   t['adverse']=t.bad*t.atr*t.qty
   nav.append(t)
   day=t.groupby('day').profit.sum()
   annual=t.groupby('year').profit.sum()
   stats.append([h,tag,size,len(t),t.qty.mean(),t.zero.sum(),t.profit.sum(),t.profit.mean(),t.draw.max(),t.adverse.mean(),t.adverse.max(),t.zero.sum()/t.bp.sum(),t.zero.sum()/t.qty.sum(),(annual>0).sum(),t.profit.sum()-day.nlargest(3).sum(),t[t.year!=2025].profit.sum(),*ci(t,t.profit)])
   if size!='one':continue
   for year,y in t.groupby('year'):
    years.append([h,tag,year,len(y),y.gross.sum(),y.half.sum(),y.zero.sum(),y.profit.sum(),y.zero.sum()/y.bp.sum()])
   if tag in ['joint','short','long']:
    for rate in [0,1,2,2.5,3,4,5]:
     v=t.zero-rate*t.bp
     costs.append([h,tag,rate,v.sum(),v.mean(),(v.groupby(t.year).sum()>0).sum(),*ci(t,v)])
    for col in ['side','slot','year']:
     for k,u in t.groupby(col):
      groups.append([h,tag,col,k,len(u),u.gross.sum(),u.zero.sum(),u.profit.sum(),u.profit.nlargest(3).sum()])
def save(k,v,cols):
 z=pd.DataFrame(v,columns=cols.split());z.to_csv(O/(k+'.csv'),index=False);return z
s=save('summary',stats,'h tag rule n qty zero net avg dd adverse worst breakBP breakUSD won drop3 ex25 lo hi')
save('annual',years,'h tag year n gross spread zero net breakBP')
save('costs',costs,'h tag rate net avg won lo hi')
save('groups',groups,'h tag field value n gross zero net top3')
m=save('matched',matches,'h uid control day net other delta risk riskOther')
print(m.groupby('h').agg({'delta':['size','mean'],'control':'nunique'}))
save('pairs',[[h,len(x),x.control.nunique(),x.delta.mean(),*ci(x,x.delta),x.risk.mean(),x.riskOther.mean()] for h,x in m.groupby('h')],'h n distinct delta lo hi risk other')
a=pd.concat(nav);a.to_csv(O/'nav.csv',index=False)
print(s.query("tag=='joint' or (h==30 and tag=='short')").round(3).to_string(index=False))
print(pd.read_csv(O/'annual.csv').query("tag=='short' and h==30").round(3))
guard()
paths=sorted(O.glob('20??-??.csv'))
u=pd.concat([pd.read_csv(p) for p in paths])
assert len(u)==7*len(q[q.risk&q.cheap])
assert not u.duplicated(['uid','h','delay']).any()
lagrows=[]
for (h,tag,rule),g in a[a.tag.isin(['joint','short','long'])].groupby(['h','tag','sizeRule']):
 x=g.merge(u,on=['uid','h'],suffixes=('','New'))
 for delay,y in x.groupby('delayNew'):
  z=y.sort_values('decision')
  assert (z.decision.values[1:]>z.leave.values[:-1]).all()
  assert np.allclose(z.paid,z.side*(z.close-z.price))
  v=z.paid*z.qty
  if delay==1000:assert np.allclose(v,z.zero)
  lagrows.append([h,tag,rule,delay,len(z),v.sum(),v.sum()/z.bp.sum(),(v-z.bp*3).sum(),(v-z.bp*5).sum(),(z.enter-z.decision).median()])
l=save('latency',lagrows,'h tag rule ms n zero limit net stress median')
print(l.query("h==30 and tag=='short' and rule=='one'").round(3))
u.to_csv(O/'quotes.csv',index=False)
z=old.query("h==30 and side==-1");w=a.query("h==30 and tag=='short' and sizeRule=='one'")
print(len(z),z.net.sum(),set(w.uid)-set(z.uid),set(z.uid)-set(w.uid))
guard()

