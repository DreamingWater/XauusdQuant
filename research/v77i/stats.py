from pathlib import Path
import pandas as pd,numpy as np,sys
O=Path(__file__).resolve().parent;P=O.parent
sys.path.insert(0,str(P/'v77g'))
from current_guard import guard
guard()
files=sorted(O.glob('20??-??.csv'));assert len(files)==120
q=pd.read_csv(P/'v77h/features.csv')
f=pd.read_csv(O/'scores.csv')
d=pd.concat([v for p in files if len(v:=pd.read_csv(p))]).merge(q[['uid','year','day','side','ready','turn','atr','decision','level','touch','move']],on='uid').merge(f,how='left',on='uid')
assert len(d)==2734*6 and not d.duplicated(['uid','h','delay']).any()
assert np.allclose(d.pnl,d.side*(d.close-d.price)-d.cost)
assert (d.enter>d.decision+d.delay).all() and (d.leave>d.decision+d.h*60000+d.delay).all()
assert (d.pnl+d.cost<=d.mfe+1e-6).all() and (-d.pnl-d.cost<=d.mae+1e-6).all()
for k in ['mfe','mae']:assert (d.sort_values('h').groupby(['uid','delay'])[k].diff().dropna()>=-1e-8).all()
d['fav']=d.mfe/d.atr;d['bad']=d.mae/d.atr;d['edge']=d.fav-d.bad
d['band']=pd.cut(d.score,[0,.2,.4,.6,.8,1],labels=False)
d.to_csv(O/'paths.csv',index=False)
m=d[d.ready&(d.delay==1000)]
rows=[];bins=[];nav=[];stats=[]
def cor(x,y):return x.rank().corr(y.rank())
rng=np.random.default_rng(771)
for h,g in m.groupby('h'):
 for label,z in [('all',g),('2024',g[g.year==2024]),('2025',g[g.year==2025]),('turn24',g[(g.year==2024)&g.turn]),('turn25',g[(g.year==2025)&g.turn]),('both',g[g.year>=2024]),('clean',g[(g.year>=2024)&(g.gap<=120000)&(g.lag<=5000)])]:
  if label!='all':
   for col in ['score','continuation','reversal','signed','trend','localMove','interior']:
    x=z[col]
    rows.append([h,label,col,len(z),*[cor(x,z[k]) for k in ['fav','bad','edge','pnl','first','mfe','mae']]])
  for band,w in [(-1,z),*list(z.groupby('band'))]:
   bins.append([h,label,band,len(w),*[w[k].mean() for k in ['mfe','mae','fav','bad','edge','gross','pnl']],100*(w.pnl>0).mean(),100*(w['first']==1).mean()])
for (h,delay),g in d[d.ready].sort_values(['decision','uid']).groupby(['h','delay']):
 for key,mask in [('ten',g.ready),('both',g.score.notna()),('high',g.score>=.6),('top',g.score>=.8),('turn',g.turn&g.score.notna()),('select',g.turn&(g.score>=.6)),('direction',g.signed>=.6)]:
  last=0;bal=peak=100000;loss=0;rets=[];annual={}
  for r in g[mask].itertuples():
   if r.decision<=last:continue
   last=r.leave;bal+=r.pnl;peak=max(peak,bal);loss=max(loss,peak-bal)
   annual[r.year]=annual.get(r.year,0)+r.pnl
   nav.append([key,h,delay,r.uid,last,bal,r.pnl])
   rets.append(r.pnl)
  stats.append([key,h,delay,len(rets),sum(rets),np.mean(rets),loss,annual.get(2024,0),annual.get(2025,0),sum(x>0 for x in annual.values())])
for name,data,cols in [('corr',rows,'h sample feature n fav bad edge pnl first mfe mae'),('bands',bins,'h sample band n mfe mae fav bad edge gross pnl win first'),('nav',nav,'tag h delay uid time nav pnl'),('accounts',stats,'tag h delay n net avg dd y24 y25 positive')]:
 pd.DataFrame(data,columns=cols.split()).to_csv(O/(name+'.csv'),index=False)
print(pd.read_csv(O/'corr.csv').query("feature=='score' and sample in ['2024','2025','both']").round(3).to_string(index=False))
print(pd.read_csv(O/'accounts.csv').query("delay==1000").round(3).to_string(index=False))
print(f[['score','trend','localMove']].rank().corr())
guard()
