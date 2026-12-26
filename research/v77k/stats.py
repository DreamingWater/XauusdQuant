from pathlib import Path
import pandas as pd,numpy as np,sys
O=Path(__file__).resolve().parent;P=O.parent
sys.path.insert(0,str(P/'v77g'))
from current_guard import guard
guard()
files=sorted(O.glob('20??-??.csv'));assert len(files)==120
d=pd.concat([x for p in files if len(x:=pd.read_csv(p))],ignore_index=True)
d['gross']=d.side*d.move;d['cost']=d.half+d.fee;d['net']=d.gross-d.cost
d['hour']=pd.to_datetime(d.decision,unit='ms').dt.hour
d['vol']=d.scale/d.mid
d['day']=pd.to_datetime(d.decision,unit='ms').dt.strftime('%Y-%m-%d')
d.to_csv(O/'paths.csv',index=False)
p=pd.read_csv(P/'v77i/paths.csv')
k=['uid','delay','h']
a=d[d.seed==0].merge(p[k+['ready','atr','pnl','decision','bad','fav','score','signed','continuation','reversal']],on=k,suffixes=('','Old'),validate='1:1')
print('matched',len(a),len(d[d.seed==0]),flush=True)
assert len(a)==16404 and np.allclose(a.net,a.pnl,atol=1e-6,rtol=0) and (a.decision==a.decisionOld).all()
a=a[a.ready].copy()
j=pd.read_csv(P/'v77j/predictions.csv')[['uid','h','treesbad']]
a=a.merge(j,on=['uid','h'],how='left',validate='m:1')
a['friction']=(a.spread+a.mid*.0003)/a.atr
a['cheap']=a.friction<=.25
a['risk']=False
for h in [15,30,60]:
 for y in range(2021,2026):
  v=a[(a.year<y)&(a.h==h)&(a.delay==1000)].treesbad.dropna()
  assert len(v)>0
  a.loc[(a.year==y)&(a.h==h),'risk']=a.treesbad<=v.quantile(.25)
a=a.sort_values(['decision','uid'])
a.to_csv(O/'signals.csv',index=False)
rng=np.random.default_rng(77)
def interval(g,delta):
 w=pd.DataFrame({'w':pd.to_datetime(g.decision,unit='ms').dt.to_period('W').values,'v':np.asarray(delta)}).groupby('w').v.agg(['size','sum'])
 if len(w)<2:return [np.nan,np.nan]
 it=rng.integers(len(w),size=(2000,len(w)))
 return np.quantile(w['sum'].values[it].sum(1)/w['size'].values[it].sum(1),[.025,.975])
rows=[];nav=[];ann=[];diag=[]
for (h,delay),g in a.groupby(['h','delay']):
 base=g.year>=2021
 all0=g.ready
 for tag,mask in [('v3',all0),('inverse',all0),('buy',all0),('sell',all0),('low',g.cheap),('recent',base),('lowR',base&g.cheap),('risk',base&g.risk),('joint',base&g.risk&g.cheap),('scored',g.score.notna()),('high',g.score>=.6)]:
  z=g[mask].copy()
  z['trade']={'buy':1,'sell':-1,'inverse':-z.side}.get(tag,z.side)
  last=0;ids=[]
  for r in z.itertuples():
   if r.decision>last:ids.append(r.Index);last=r.exit
  z=z.loc[ids].copy();z['tag']=tag
  z['result']=z.trade*z.move-z.cost
  z['nav']=100000+z.result.cumsum()
  z['dd']=np.maximum.accumulate(np.r_[1e5,z.nav])[1:]-z.nav
  nav.append(z)
  y=z.groupby('year').result.agg(['size','sum'])
  for yr,r in y.iterrows():ann.append([h,delay,tag,yr,r['size'],r['sum']])
  rows.append([h,delay,tag,len(z),z.result.sum(),z.result.mean(),(z.trade*z.move).mean(),z.cost.mean(),z.dd.max(),z.bad.mean() if tag not in ['buy','sell','inverse'] else np.nan,(y['sum']>0).sum(),len(y),*interval(z,z.result)])
 if delay==1000:
  for year in [0,2024,2025]:
   z=g if not year else g[g.year==year]
   for key,sel in [('all',z.ready),('cheap',z.cheap),('expensive',~z.cheap)]:
    x=z[sel]
    diag.append([h,year,key,len(x),x.gross.mean(),x.half.mean(),x.fee.mean(),x.net.mean(),(x.gross>0).mean(),x.bad.mean(),x.fav.mean()])
def save(name,rows,cols):
 f=pd.DataFrame(rows,columns=cols.split());f.to_csv(O/(name+'.csv'),index=False);return f
save('annual',ann,'h delay tag year n net')
s=save('summary',rows,'h delay tag n net avg gross cost dd bad positive years lo hi')
pd.concat(nav).to_csv(O/'nav.csv',index=False)
save('cost',diag,'h year tag n gross spread fee net hit bad fav')
print(s.query("delay==1000")[['h','tag','n','net','avg','bad','positive']].round(3).to_string(index=False))
guard()
contr=[];paired=[];scoreRows=[];controls=[]
snap=pd.read_csv(P/'v77/out.csv',low_memory=False).query("method=='V3'").copy()
snap['decision']=pd.DatetimeIndex(snap.time).asi8//1000000
for h,g in d[(d.delay==1000)&d.ok].groupby('h'):
 u=g[g.seed==0].set_index('uid');r=g[g.seed!=0]
 z=snap[['decision']].join(u[['net','gross']]).join(r.groupby('uid')[['net','gross']].sum().div(5).add_prefix('rand')).fillna(0)
 for k0 in ['gross','net']:
  delta=z[k0]-z['rand'+k0]
  contr.append([h,'universe',k0,len(z),z[k0].mean(),z['rand'+k0].mean(),delta.mean(),*interval(z,delta)])
 f=r.merge(u.reset_index(),on='uid',suffixes=('R',''))
 f=f[(f.hourR==f.hour)&((f.spreadR-f.spread).abs()<=.1)&((f.volR/f.vol-1).abs()<=.1)].copy()
 f['difference']=f.net-f.netR
 paired.append(f)
 z=f.groupby('uid')[['decision','gross','grossR','net','netR']].mean()
 for k0 in ['gross','net']:
  delta=z[k0]-z[k0+'R']
  contr.append([h,'matched',k0,len(z),z[k0].mean(),z[k0+'R'].mean(),delta.mean(),*interval(z,delta)])
 z=a[(a.h==h)&(a.delay==1000)]
 for name,gg in [('direction',z),('longSide',z[z.side==1]),('shortSide',z[z.side==-1])]:
  delta=2*gg.gross
  contr.append([h,name,'net',len(gg),gg.net.mean(),(-gg.gross-gg.cost).mean(),delta.mean(),*interval(gg,delta)])
 for year,g0 in z[z.score.notna()].groupby('year'):
  pairs=[]
  for _,b0 in g0.groupby(['hour','side']):
   w=b0[['vol','friction']].values
   dist=abs(np.log(w[:,None,0]/w[None,:,0]))/.20+abs(w[:,None,1]-w[None,:,1])/.10
   ids=np.transpose(np.where(np.triu(dist<=1,1)))
   used=set()
   for i,j0 in sorted(ids,key=lambda ij:dist[tuple(ij)]):
    if i in used or j0 in used:continue
    used.update([i,j0]);pairs.append([b0.index[i],b0.index[j0]])
  for col in ['score','signed','continuation','reversal']:
   g1=g0.loc[[i for i,j0 in pairs]].reset_index(drop=True);g2=g0.loc[[j0 for i,j0 in pairs]].reset_index(drop=True)
   sign=np.sign(g1[col]-g2[col])
   diff=(g1.net-g2.net)*sign
   signs=rng.choice([-1,1],size=(5000,len(diff)))
   pv=(1+(abs((signs*diff.values).mean(1))>=abs(diff.mean())).sum())/5001
   scoreRows.append([h,year,col,len(g0),len(diff),g0[col].rank().corr(g0.net.rank()),diff.mean(),pv,((g1.bad-g2.bad)*sign).mean()])
   if col=='score':
    for i,j0 in pairs:controls.append([h,year,g0.loc[i,'uid'],g0.loc[j0,'uid']])
pd.concat(paired).to_csv(O/'matched.csv',index=False)
save('controls',controls,'h year uid1 uid2')
print(save('contrasts',contr,'h group metric n left right diff lo hi').round(4).to_string(index=False))
print(save('structure',scoreRows,'h year feature n pairs rho diff p bad').query("feature=='score'").round(3).to_string(index=False))
guard()
