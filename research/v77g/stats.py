from current_guard import guard,R as O
import numpy as np,pandas as pd
guard()
paths=sorted(O.glob('20??-??.csv'))
assert len(paths)==120
d=pd.concat([g for p in paths if len(g:=pd.read_csv(p))],ignore_index=True).sort_values(['D','time','side'])
assert d.year.between(2016,2025).all() and not d.duplicated(['time','side','method','wait','sc']).any()
assert np.allclose(d.side*(d.close-d.price)-d.fee,d.net) and np.allclose(d.net*d.oz,d.original)
assert (d.entry>d.D+np.where(d.sc=='stress',3000,1000)).all() and (d.exit>d.entry).all()
d['mid']=d.net+d.fee+d.spread
d['fixed']=d.hour.isin([8,12,15])
d.to_csv(O/'paths.csv',index=False)
old=pd.read_csv(O.parent/'v77e/accounts.csv').query("kind==3 and group=='all'")
v=d[d.method.eq('V3')&d.near]
b=d[d.method.eq('box')]
rep=v.query("wait==15 and confirm and ok").merge(old[['sc','uid','entry','exit','oz','net']],on=['sc','uid'],suffixes=('','Old'),validate='1:1')
print('rep',len(rep),len(old),set(old.uid)-set(rep.uid),flush=True)
assert len(rep)==len(old)==183
for k in ['entry','exit','oz']:assert (rep[k]==rep[k+'Old']).all()
assert np.allclose(rep.original,rep.netOld,rtol=0,atol=1e-6)
rep.to_csv(O/'original61.csv',index=False)
tot=[];curves=[];years=[]
def account(tag,x):
 for (sc,w),g in x.groupby(['sc','wait']):
  ids=[];last=0
  for r in g.itertuples():
   if r.D>last:ids.append(r.Index);last=r.exit
  z=g.loc[ids].copy()
  assert (z.D.values[1:]>z.exit.values[:-1]).all()
  z['tag']=tag
  pre=np.r_[0,z.net.cumsum().values[:-1]]
  top=np.maximum.accumulate(np.r_[0,(pre+z.high.values)[:-1]])
  z['draw']=np.maximum(z.dd,top-pre-z.low)
  z['nav']=100000+z.net.cumsum()
  curves.append(z)
  yr=z.groupby('year').net.agg(['size','sum'])
  for year,h in yr.iterrows():years.append([tag,sc,w,year,h['size'],h['sum']])
  tot.append([tag,sc,w,len(g),len(z),z.net.sum(),z.net.mean(),z.mid.sum(),z.spread.sum(),z.fee.sum(),z.draw.max(),z.floating.max(),(z.net>0).mean()*100,(yr['sum']>0).sum(),z.net.nlargest(3).sum(),z.net[z.year<=2020].sum(),z.net[z.year.between(2021,2023)].sum(),z.net[z.year>=2024].sum()])
for tag,x in [('V3',v),('fixed',b[b.fixed]),('other',b[~b.fixed]),('all',b)]:
 account(tag,x[x.ok])
 account(tag+'C',x[x.ok&x.confirm&(x.wait>0)])
a=pd.concat(curves)
assert set(a.query("tag=='V3C' and wait==15 and sc=='main'").uid)==set(old.uid)
a.to_csv(O/'accounts.csv',index=False)
s=pd.DataFrame(tot,columns='tag sc wait candidates n net mean mid spread fee dd floating win positive top3 early middle late'.split())
s.to_csv(O/'summary.csv',index=False)
pd.DataFrame(years,columns='tag sc wait year n net'.split()).to_csv(O/'annual.csv',index=False)
rng=np.random.default_rng(77)
pairs=[]
def diff(name,p,x,y):
 delta=p[x]-p[y]
 wk=pd.to_datetime(p.index.get_level_values('time'),utc=True).tz_localize(None).to_period('W')
 m=delta.groupby(wk).agg(['size','sum'])
 ix=rng.integers(len(m),size=(3000,len(m)))
 lo,hi=np.quantile(m['sum'].values[ix].sum(1)/m['size'].values[ix].sum(1),[.025,.975])
 pairs.append([name,len(p),p[x].mean(),p[y].mean(),delta.mean(),lo,hi])
for name,g in [('V3',v),('box',b)]:
 p=g.query("sc=='main' and ok").pivot(index=['time','side'],columns='wait',values='net').dropna()
 for w in [5,10,15]:diff(name+' '+str(w)+'−0',p,w,0)
for w in [0,5,10,15]:
 z=pd.concat([v,b[b.fixed]]).query("sc=='main' and ok and wait==@w")
 p=z.pivot(index=['time','side'],columns='method',values='net').dropna()
 diff('V3−box '+str(w),p,'V3','box')
pd.DataFrame(pairs,columns='pair n left right delta lo hi'.split()).to_csv(O/'pairs.csv',index=False)
print(s.query("sc=='main' and (wait==15 or tag=='V3')")[['tag','wait','n','net','mean','dd','positive']].round(3).to_string(index=False))
over=[]
for w in [0,5,10,15]:
 for filt in [0,1]:
  if not w and filt:continue
  z=pd.concat([v,b[b.fixed]]).query("sc=='main' and ok and wait==@w")
  if filt:z=z[z.confirm]
  p=z.pivot(index=['time','side'],columns='method',values='net')
  for label,x in [('两者',p.dropna()),('仅V3',p[p.box.isna()]),('仅箱沿',p[p.V3.isna()]),('并集',p)]:
   over.append([w,'确认' if filt else '无',label,len(x),x.V3.sum(),x.box.sum(),x.V3.sum()-x.box.sum()])
pd.DataFrame(over,columns='wait filt label n v3 box diff'.split()).to_csv(O/'overlap.csv',index=False)
