import pandas as pd,numpy as np,sys
from pathlib import Path
O=Path(__file__).resolve().parent;P=O.parent
sys.path.insert(0,str(P/'v77g'))
from current_guard import guard
guard()
files=sorted(O.glob('20??-??.csv'));assert len(files)==120
d=pd.concat([g for p in files if len(g:=pd.read_csv(p))],ignore_index=True).sort_values(['D','uid'])
assert not d.duplicated(['uid','stage','delay']).any() and d.year.between(2016,2025).all()
assert (d.entry>d.D+d.delay).all() and (d.exit>d.D+1800000+d.delay).all()
assert np.allclose(d.side*(d.close-d.price)-d.fee,d.net)
d['day']=pd.to_datetime(d.D,unit='ms').dt.strftime('%Y-%m-%d')
d['valid']=(d.gap<=120000)&(d.stale<=5000)
d['lead']=d.far-d.recent
d['type']=np.select([(d.lead>=.3)&(d.recent>=.1),(d.lead<=-.3)&(d.recent>=.1)&(d.recovery>=.3)],['drive','fade'],'rest')
d['paid']=d.gross-d.spread
old=pd.read_csv(P/'v77l/nav.csv').query("tag=='short' and h==30 and sizeRule=='one'")
d['legacy']=d.uid.isin(old.uid)
d.to_csv(O/'paths.csv',index=False)
m=d[d.delay==1000];r=m[m.legacy]
x=r[r.stage=='wait15'].merge(old[['uid','profit','entry','exit']],on='uid',suffixes=('','Old'))
assert len(x)==107 and np.allclose(x.net,x.profit) and (x.entry==x.entryOld).all() and (x.exit==x.exitOld).all()
print('reconciled',len(x),x.net.sum(),flush=True)
old2=pd.read_csv(P/'v77i/paths.csv').query('h==30')
check=d[d.stage=='wait15'].merge(old2[['uid','delay','pnl']],on=['uid','delay'],validate='1:1')
assert len(check)==5468 and np.allclose(check.net,check.pnl)
rng=np.random.default_rng(7713)
def ci(z,delta):
 w=pd.DataFrame(dict(w=pd.to_datetime(z.day).dt.to_period('W').values,v=np.asarray(delta))).groupby('w').v.agg(['size','sum'])
 if len(w)<2:return [np.nan]*2
 j=rng.integers(len(w),size=(2000,len(w)))
 return np.quantile(w['sum'].values[j].sum(1)/w['size'].values[j].sum(1),[.025,.975])
def save(name,rows,cols):
 z=pd.DataFrame(rows,columns=cols.split());z.to_csv(O/(name+'.csv'),index=False);return z
rows=[];annual=[];nav=[];pairs=[];desc=[]
for (delay,side,stage),g in d[d.valid].groupby(['delay','side','stage']):
 for typ in ['all','drive','fade','rest']:
  z=g if typ=='all' else g[g.type==typ]
  if not len(z):continue
  ids=[];last=0
  for j in z.itertuples():
   if j.D>last:ids.append(j.Index);last=j.exit
  a=z.loc[ids].copy();a['group']=typ
  a['nav']=100000+a.net.cumsum()
  a['dd']=np.maximum.accumulate(np.r_[100000,a.nav])[1:]-a.nav
  nav.append(a)
  y=a.groupby('year').net.agg(['size','sum'])
  for yr,b in y.iterrows():annual.append([delay,side,stage,typ,yr,b['size'],b['sum']])
  rows.append([delay,side,stage,typ,len(g),len(z),len(a),a.gross.sum(),a.paid.sum(),a.net.sum(),a.net.mean(),(a.net>0).mean()*100,a.dd.max(),a.mfe.mean(),a.mae.mean(),(y['sum']>0).sum(),len(y),a.net[a.year<=2020].sum(),a.net[a.year.between(2021,2023)].sum(),a.net[a.year>=2024].sum(),a.net.sum()-a.groupby('day').net.sum().nlargest(3).sum(),*ci(a,a.net)])
s=save('summary',rows,'delay side stage group pool signals n gross paid net avg win dd mfe mae positive years early middle late drop3 lo hi')
pd.concat(nav).to_csv(O/'nav.csv',index=False)
save('annual',annual,'delay side stage group year n net')
for scope,g in [('old',r),('short',m[m.valid&(m.side==-1)]),('long',m[m.valid&(m.side==1)])]:
 base=g[g.stage=='touch'].set_index('uid')
 for stage,z in g.groupby('stage'):
  h=z[z.uid.isin(base.index)].set_index('uid')
  b=base.loc[h.index]
  diff=h.net-b.net
  pairs.append([scope,stage,len(h),b.net.mean(),h.net.mean(),diff.mean(),*ci(h,diff),((h.mid-b.mid)*h.side).mean(),(h.D-b.D).median()/60000,h.net.sum()])
  if scope=='short':
   for won,t in z.groupby(z.net>0):
    desc.append([stage,int(won),len(t),*t[['lead','pre','recent','recovery','give']].median().values,(t.mae/t.atr).median(),(t.mfe/t.atr).median()])
save('paired',pairs,'scope stage n base avg delta lo hi moved wait net')
save('structure',desc,'stage win n lead pre recent recovery give mae mfe')
print(s.query("delay==1000 and side==-1")[['stage','group','n','paid','net','avg','positive','early','middle','late']].round(2).to_string(index=False))
guard()
