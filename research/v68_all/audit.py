from pathlib import Path
import sys,pandas as pd,numpy as np,joblib,warnings
R=Path(__file__).resolve().parent;P=R.parent;sys.path.insert(0,str(P/'factor_deep3'))
from guard import guard
guard();warnings.filterwarnings('ignore')
v=pd.read_parquet(P/'v65/candidates.parquet');assert v.time.dt.year.max()==2025
g=pd.read_parquet(P/'r7_run/grid.parquet');assert g.index.max().year==2025
def pnl(t,s,h):
 u=t+pd.Timedelta(seconds=1);a=g.reindex(u);b=g.reindex(u+pd.Timedelta(minutes=h))
 return np.where(s==1,b.bid.values-a.ask.values,a.bid.values-b.ask.values)*20000/(a.bid.values+a.ask.values)-3
e=v[v.event>0].copy();e['year']=e.time.dt.year
for h in [30,60,120,240]:e['n'+str(h)]=pnl(e.time,e.side,h)
e['same']=e.groupby(['date','event']).cumcount()+1;e['seq8']=e.groupby('date').cumcount()+1
e.to_csv(R/'eight.csv',index=False)
a=e[e.event.isin([1,5,7])].copy();a['seq']=a.groupby('date').cumcount()+1
m=pd.read_parquet(P/'bars_checked/train_2016_2025/M5.parquet')
m=m[m.full_minutes&m.in_23h_window&~m.ambiguous_open&~m.ambiguous_close].set_index('available_utc')
s=a.side;c=a.close;w=a.hi-a.lo
x=pd.DataFrame(dict(width=a.width,trend=s*a.score,efficiency=a.eff,body=s*(c-a.open)/w,position=s*(a.position-.5),trigger=s*(c-a.prev)/w,prior=s*(a.prev-a.start)/w,spread=((m.ask_close-m.bid_close)*20000/(m.ask_close+m.bid_close)).reindex(a.time).values,range=(a.high-a.low)/w,slot=a.slot))
for k in [1,5,7]:x['E'+str(k)]=(a.event==k).astype(float)
b=pd.read_parquet(P/'bars_checked/train_2016_2025/M15.parquet').set_index('available_utc');close=(b.bid_close+b.ask_close)/2
for k in [4,12,32]:
 x['ret'+str(k)]=close.pct_change(k).reindex(a.time).values*10000*s
 x['vol'+str(k)]=close.pct_change().rolling(k).std().reindex(a.time).values*10000
 x['eff'+str(k)]=(close.diff(k).abs()/close.diff().abs().rolling(k).sum()).reindex(a.time).values
assert np.isfinite(x).all().all()
anchor=np.select([a.event==1,a.event==5],[(a.prev+c)/2,a.hi],default=a.lo)
hit=False
for mode in ['C','R']:
 live=np.ones(len(a),bool);wait=np.full(len(a),np.nan)
 for i in range(1,7):
  r=m.reindex(a.time+pd.Timedelta(minutes=5*i))
  o,h,l,z=[(r['bid_'+j].values+r['ask_'+j].values)/2 for j in ['open','high','low','close']]
  live=live&np.isfinite(z)&(s*(z-anchor)>=-.1*w)
  if mode=='C':cond=s*(z-np.where(s==1,a.high,a.low))>0
  else:
   hit=hit|(s*(np.where(s==1,l,h)-anchor)<=.05*w);cond=hit&(s*(z-anchor)>0)
  ok=live&cond&(s*(z-o)>0);wait[ok]=5*i;live=live&~ok
 a[mode]=wait;a[mode+'net']=pnl(a.time+pd.to_timedelta(wait,unit='m'),s,120)
old=pd.read_csv(P/'v68/oof.csv',parse_dates=['time'])
for y in range(2021,2026):
 mask=a.year==y;models=joblib.load(P/'v68'/f'{y}.joblib');u=old[old.time<pd.Timestamp(str(y),tz='UTC')-pd.Timedelta(days=7)]
 ps=[];hs=[]
 for k,sign in [('pinvalid',1),('ploss',1),('q10',-1)]:
  vals=np.sort(u[k]*sign)
  pred=models[k].predict(x[mask]) if sign<0 else np.mean([models[n+'_'+k[1:]].predict_proba(x[mask])[:,1] for n in ['LR','LGB','XGB']],0)
  ps.append(np.searchsorted(vals,pred*sign)/len(u));hs.append(np.searchsorted(vals,u[k]*sign)/len(u))
 a.loc[mask,'risk']=np.mean(ps,0);a.loc[mask,'pass50']=np.mean(ps,0)<=np.median(np.mean(hs,0))
a.to_csv(R/'three.csv',index=False)
d=a[a.year>=2021];r=d[d.pass50.eq(True)]
ref=pd.read_csv(P/'v68/pred.csv',parse_dates=['time']).set_index('time');u=d[d.same==1]
assert np.allclose(ref.net120,u.n120) and np.array_equal(ref.r50,u.pass50)
assert np.array_equal(ref.c30,u.C.notna())
days=pd.DataFrame(index=sorted(v.date.unique()))
for k,t in [('eight',e),('three',a),('confirmed',a[a.C.notna()]),('retest',a[a.R.notna()]),('risk50',r)]:days[k]=t.groupby('date').size().reindex(days.index,fill_value=0)
days.loc[days.index<'2021','risk50']=np.nan;days.to_csv(R/'daily.csv')
print(days.loc['2021':].agg(['sum','mean','max']));print(d.groupby('year').n120.agg(['size','mean']));print(r.groupby('year').n120.agg(['size','mean']));guard()
