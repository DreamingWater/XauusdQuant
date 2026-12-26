import sys
from pathlib import Path
O=Path(__file__).resolve().parent;P=O.parent
sys.path.insert(0,str(P/'v77g'))
from current_guard import guard
import pandas as pd,numpy as np,base64
from PIL import Image,ImageDraw,ImageFont
guard()
def read(k):return pd.read_csv(O/(k+'.csv'))
e=read('events').set_index('id').join(read('scores').set_index('id')[['long5','long20','L','B','S']])
rng=np.random.default_rng(77)
def ci(t,val):
 w=pd.DataFrame(dict(week=t.D.values//604800000,v=np.asarray(val))).groupby('week').v.agg(['size','sum'])
 i=rng.integers(len(w),size=(1000,len(w)))
 return np.quantile(w['sum'].values[i].sum(1)/w['size'].values[i].sum(1),[.025,.975])
def take(t):
 ids=[];last=0
 for i,d,z in zip(t.index,t.D,t.exit):
  if d>last:ids.append(i);last=z
 return t.loc[ids].copy()
nav=[];out=[];pairs=[];recovery=[];ann=[]
def ac(g,tag,w,n,delay):
 if not len(g):return
 a=take(g);a['nav']=100000+a.net.cumsum();a['dd']=a.nav.cummax().clip(lower=1e5)-a.nav
 a['tag']=tag
 y=a.groupby('year').net.agg(['size','sum'])
 for yr,v in y.iterrows():ann.append([w,tag,n,delay,yr,v['size'],v['sum']])
 out.append([w,tag,n,delay,len(g),len(a),a.gross.mean(),(a.net+a.fee).mean(),a.net.mean(),a.net.sum(),(a.net>0).mean()*100,a.dd.max(),len(y),(y['sum']>0).sum(),a[a.year<2025].net.mean(),take(g[g.lag<=5000]).net.mean(),(a.lag>5000).sum(),*ci(a,a.net)])
 nav.append(a[['tag','year','D','entry','exit','price','close','fee','gross','net','n','delay','nav','dd','w']])
for w,g in e[e.w>0].groupby('w'):
 for name in ['half','full','meansec']:
  h=g[g.dev>0] if name=='meansec' else g
  v=h[name]
  recovery.append([w,name,len(h),h['drop'].mean(),h.speed.median(),h.slow.mean()*100,*[v.between(0,n*60).mean()*100 for n in (5,15,30,60)],v[v>=0].median(),h.peak.mean(),h.low.mean()])
for delay in [1000,3000]:
 for n in [30,0,5,15,60]:
  u=pd.read_parquet(O/'trades.parquet',filters=[('delay','=',delay),('n','=',n)])
  x=e.join(u.set_index('id')).sort_values('D')
  ctrl=x[x.w==0].set_index('snap')
  for w,g in x.groupby('w'):
   if n!=0:ac(g,'base',w,n,delay)
   if not w:continue
   v=g[g.dev>0]
   if n in [0,30]:ac(v,'below',w,n,delay)
   if n!=30:continue
   if delay==1000:
    l=g[g['snap'].isin(ctrl.index)]
    r=ctrl.loc[l['snap']]
    diff=l.net.values-r.net.values
    pairs.append([w,len(l),l.net.mean(),r.net.mean(),diff.mean(),*ci(l,diff),(pd.Series(diff).groupby(l.year.values).mean()>0).sum()])
   for k,m in dict(brake=g.slow,accel=~g.slow,deep=g.dev>=1,near=g.dev.between(0,1),cheap=g.rate<=.2,combo=g.slow&(g.dev>=1)&(g.rate<=.2),fast=g.speed>1.8*np.sqrt(60*60/300/w)).items():ac(g[m],k,w,n,delay)
   for col in ['long5','long20','L','B']:
    for j in range(3):ac(g[g[col]==j],col+str(j),w,n,delay)
   for yr in [2024,2025]:
    z=g[(g.year==yr)&g.long5.notna()&g.B.notna()]
    for k,m in dict(all=z.D>0,up=z.B==0,pull=(z.long5==0)&(z.L==2),flat=(z.long5==1)&z.slow,turn=(z.long5!=2)&(z.B==0)&z.slow).items():ac(z[m],k+str(yr),w,n,delay)
 guard()
def save(data,name,cols):
 df=pd.DataFrame(data,columns=cols.split());df.to_csv(O/(name+'.csv'),index=False);return df
s=save(out,'summary','w tag n delay candidates size gross paid avg net win dd years positive before fresh late lo hi')
save(ann,'annual','w tag n delay year size net')
save(pairs,'pairs','w size actual ctrl delta lo hi positive')
save(recovery,'recovery','w target size drop speed slow m5 m15 m30 m60 seconds peak low')
pd.concat(nav).to_parquet(O/'nav.parquet')
print(s.query("delay==1000 and n==30 and tag=='base'").round(3).to_string(index=False))
print(s.query("avg>0 and delay==1000")[['w','tag','size','avg','lo','hi']].round(3).to_string(index=False)[:900])
guard()
ctrl=[]
fixed=pd.read_parquet(O/'trades.parquet',filters=[('delay','=',1000),('n','=',30)]).set_index('id')
dyn=pd.read_parquet(O/'trades.parquet',filters=[('delay','=',1000),('n','=',0)]).set_index('id')
for w,g in e[(e.w>0)&(e.dev>0)].join(fixed).groupby('w'):
 hit=g.meansec.between(0,1800)
 d=dyn.loc[g.index]
 assert np.allclose(g.net[~hit],d.net[~hit])
 diff=d.net-g.net
 ctrl.append([w,len(g),hit.mean()*100,d.net[hit].mean(),d.net[~hit].mean(),d.net.mean(),g.net.mean(),diff.mean(),*ci(g,diff),100*(d.net[hit]>0).mean(),(g.D[hit]+g.meansec[hit]*1000<=g.entry[hit]).sum()])
save(ctrl,'exits','w size hit gain loss dynamic fixed delta lo hi win late')
print(read('exits').round(3).to_string(index=False))
