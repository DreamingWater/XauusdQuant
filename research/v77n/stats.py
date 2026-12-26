from pathlib import Path
import sys,pandas as pd,numpy as np
O=Path(__file__).resolve().parent;P=O.parent
sys.path.insert(0,str(P/'v77g'))
from current_guard import guard
guard()
files=sorted(O.glob('20??-??.csv'));assert len(files)==120
d=pd.concat([pd.read_csv(f) for f in files],ignore_index=True)
assert not d.duplicated(['snap','kind','side','rand','mode','delay']).any()
assert np.allclose(d.side*(d.close-d.price),d.net+d.fee)
assert ((d.entry>d.D+d.delay)&(d.exit>d.D+1800000+d.delay)).all()
assert ((d.state=='fake')==(d.back>0)).all()
f=d[d.state=='fake']
assert ((f.touch<=f.breach)&(f.breach<f.back)&(f.back<=f.touch+900000)).all()
assert (d.D==np.where(d['mode']=='wait',d.touch+900000,d.back)).all()
d['year']=pd.to_datetime(d.snap,unit='ms').dt.year
assert d.year.between(2016,2025).all()
d['day']=pd.to_datetime(d.snap,unit='ms').dt.strftime('%Y-%m-%d')
d['duration']=(d.back-d.breach)/1000
d['speed']=(d.depth+.05)/np.maximum(.001,d.duration)*60
d['ratio']=d.after/d.before
d['paid']=d.net+d.fee
d=d.sort_values(['D','snap','side'])
d[(d.delay==1000)&(d['mode']=='wait')].to_csv(O/'events.csv',index=False)
rng=np.random.default_rng(77)
def ci(g,val):
 w=pd.DataFrame({'v':np.asarray(val),'w':pd.to_datetime(g.day).dt.to_period('W').values}).groupby('w').v.agg(['size','sum'])
 ix=rng.integers(len(w),size=(2000,len(w)))
 return np.quantile(w['sum'].values[ix].sum(1)/w['size'].values[ix].sum(1),[.025,.975])
def save(n,data,cols):
 t=pd.DataFrame(data,columns=cols.split());t.to_csv(O/(n+'.csv'),index=False);return t
rows=[];nav=[];ann=[];pair=[];parts=[];signals=[]
def account(name,g,delay,cool=0):
 last=0;ids=[]
 for r in g.itertuples():
  if r.D>last:ids.append(r.Index);last=max(r.exit,r.D+cool)
 a=g.loc[ids].copy();a['tag']=name
 assert (a.D.values[1:]>a.exit.values[:-1]).all()
 a['nav']=1e5+a.net.cumsum();a['dd']=np.maximum.accumulate(np.r_[1e5,a.nav])[1:]-a.nav
 nav.append(a)
 y=a.groupby('year').net.agg(['size','sum'])
 for yr,r in y.iterrows():ann.append([name,delay,yr,r['size'],r['sum']])
 rows.append([name,delay,len(g),len(a),a.gross.sum(),a.paid.sum(),a.net.sum(),a.net.mean(),100*(a.net>0).mean(),a.dd.max(),(y['sum']>0).sum(),a.net[a.year<=2020].sum(),a.net[a.year.between(2021,2023)].sum(),a.net[a.year>=2024].sum(),a.net.sum()-a.groupby('day').net.sum().nlargest(3).sum(),*ci(a,a.net)])
d['lag']=np.maximum(d.entry-d.D-d.delay,d.exit-d.D-1800000-d.delay)
d.groupby(['mode','delay']).lag.agg(['size','max',lambda x:(x>5000).sum()]).to_csv(O/'lag.csv')
for delay,raw in d[d.lag<=5000].groupby('delay'):
 x=raw[(raw['mode']=='wait')&raw.ok]
 for kind in ['hour','four','day']:
  r=x[(x.kind==kind)&(x['rand']==0)]
  g=r[r.state=='fake']
  c=x[(x.kind==kind)&(x['rand']==1)&(x.state=='fake')]
  account(kind,g,delay)
  account(kind+'Rand',c,delay)
  account(kind+'Plain',r[r.state=='plain'],delay)
  account(kind+'Break',r[r.state=='failed'],delay)
  account(kind+'Now',raw[(raw['mode']=='instant')&(raw.kind==kind)&(raw['rand']==0)],delay)
  if delay==1000:
   z=g.merge(c,on=['snap','side'],suffixes=('','C'))
   diff=z.net-z.netC
   pair.append([kind,len(z),g.net.mean(),c.net.mean(),z.net.mean(),z.netC.mean(),diff.mean(),*ci(z,diff)])
   if kind=='hour':
    signals.append(z)
    for key,m in dict(fast=g.duration<=60,shallow=g.depth<=.5,again=g.second==1,hold=g.z>=.05,acc=g.acc>0,denser=g.ratio>=1,spread=g.spread<=g.initial,quick=g.speed>=.5).items():
     for k in [True,False]:
      t=g[m==k]
      parts.append([key,k,len(t),t.depth.median(),t.duration.median(),t.gross.mean(),t.paid.mean(),t.net.mean(),(t.net>0).mean()*100,*ci(t,t.net)])
 h=x[(x.kind=='hour')&(x['rand']==0)&(x.state=='fake')]
 for tag,mask in dict(box=h.box,multi=h.multi,short=h.side==-1,long=h.side==1,clean=h.second==0,fast=h.duration<=60,held=h.z>=.05,combo=(h.second==0)&(h.z>=.05)&(h.duration<=60)).items():account(tag,h[mask],delay)
 account('cool',h,delay,7200000)
 account('union',x[(x['rand']==0)&(x.state=='fake')].sort_values(['D','kind']),delay)
s=save('summary',rows,'tag delay candidates n gross paid net avg win dd positive early middle late drop3 lo hi'.split() if False else 'tag delay candidates n gross paid net avg win dd positive early middle late drop3 lo hi')
save('annual',ann,'tag delay year n net')
save('pairs',pair,'kind n real random left right delta lo hi')
save('process',parts,'feature on n depth seconds gross paid net win lo hi')
pd.concat(signals).to_csv(O/'paired_paths.csv',index=False)
pd.concat(nav).to_csv(O/'nav.csv',index=False)
print(s.query('delay==1000')[['tag','n','paid','net','avg','positive']].round(3).to_string(index=False))
guard()

x=d[(d.delay==1000)&(d['mode']=='wait')&d.ok&(d.lag<=5000)&(d.kind=='hour')&(d['rand']==0)].copy()
x['slot']=x.snap//3600000%24
x['vol']=np.floor(np.log(x.atr)*3)
x['sp']=np.floor(x.initial/.1)
pairs=[]
for _,t in x.groupby(['year','slot','side','vol','sp']):
 l=t[t.state=='fake'];r=t[t.state=='plain']
 if not len(l)*len(r):continue
 pool=list(r.index)
 for i in l.index:
  if not pool:break
  j=min(pool,key=lambda j:abs(x.at[i,'snap']-x.at[j,'snap']))
  pool.remove(j);pairs.append([i,j])
i,j=np.array(pairs).T
l=x.loc[i];r=x.loc[j]
assert r.index.is_unique and l.index.is_unique
v=pd.DataFrame(dict(fake=l.snap.values,plain=r.snap.values,side=l.side.values,year=l.year.values,F=l.net.values,P=r.net.values))
v['diff']=v.F-v.P;v.to_csv(O/'ordinary.csv',index=False)
print(v.groupby('year')['diff'].agg(['size','mean']),v[['F','P','diff']].mean())
