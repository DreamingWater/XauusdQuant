from pathlib import Path
import pandas as pd,numpy as np
R=Path(__file__).resolve().parent;P=R.parent
d=pd.read_csv(R/'states.csv',parse_dates=['time']);d['id']=-1;d.loc[d.event>0,'id']=np.arange(12395)
s=pd.read_csv(P/'v75/signals.csv',parse_dates=['time'])
assert s.time.equals(d.time[d.event>0].reset_index(drop=True))
g=pd.read_parquet(P/'r7_run/grid.parquet');assert g.index.max().year==2025
T=d.time
for j in [-60,-30,-15,0,15,30,60,120]:
 t=T+pd.Timedelta(minutes=j,seconds=1);q=g.reindex(t);ok=(q.when-t.array.asi8/1e6).between(1,60000)
 b,a=q.bid.where(ok).values,q.ask.where(ok).values
 d['m'+str(j)]=(b+a)/2;d['sp'+str(j)]=(a-b)/2
d['vol']=d.width
pools={k:b.index.to_numpy() for k,b in d[d.event==0].groupby(['quarter','slot','state'])}
control=[]
for r in d.itertuples():
 if not r.event:control.append(-1);continue
 idx=pools.get((r.quarter,r.slot,r.state),np.array([],dtype=int))
 gap=abs(np.log(d.vol.values[idx]/r.width))
 control.append(idx[gap.argmin()] if len(idx) and gap.min()<=np.log(1.5) else -1)
d['control']=control
def profit(t,side,j,h):
 return ((t['m'+str(h)].values-t['m'+str(j)].values)*side-t['sp'+str(j)].values-t['sp'+str(h)].values)*1e4/t['m'+str(j)].values-3
e=d[d.event>0].copy();c=d.loc[e.control.clip(lower=0)];side=e.side.values
for h in [15,30,60,120]:
 y=profit(e,side,0,h);p=profit(c,side,0,h);p[e.control<0]=np.nan
 e['net'+str(h)]=y;e['ctrl'+str(h)]=p
 e['gross'+str(h)]=(e['m'+str(h)]-e.m0)*side*10000/e.m0
for j in [-60,-30,-15]:e['prior'+str(-j)]=(e.m0-e['m'+str(j)])*side*10000/e['m'+str(j)]
e['early']=profit(e,side,-15,120);e['ctrlTime']=c.time.values;e.loc[e.control<0,'ctrlTime']=pd.NaT
ok=e.net120.notna().values&s.n120.notna().values;assert np.allclose(e.net120.values[ok],s.n120[ok])
e.to_csv(R/'signals.csv',index=False)
rng=np.random.default_rng(76);W=rng.multinomial(40,[1/40]*40,size=30000)
rows=[]
for ev,t in e.groupby('event'):
 for h in [15,30,60,120]:
  k=str(h);b=t.dropna(subset=['net'+k,'ctrl'+k]);y=b['net'+k];p=b['ctrl'+k];diff=y-p
  ix=((b.year-2016)*4+b.time.dt.quarter-1).values
  n=W@np.bincount(ix,minlength=40);r=W@np.bincount(ix,weights=diff,minlength=40)
  lo,hi=np.quantile(r[n>0]/n[n>0],[.025/32,1-.025/32])
  rows.append([ev,h,len(t),len(b),b.control.nunique(),b.prior60.mean(),b.prior15.mean(),b['gross'+k].mean(),(b['gross'+k]>0).mean(),y.mean(),p.mean(),diff.mean(),lo,hi,(diff.groupby(b.year).mean()>0).sum()])
a=pd.DataFrame(rows,columns='E horizon total n unique pre60 pre15 post correct net control delta lo hi years'.split());a.to_csv(R/'events.csv',index=False)
print(a[a.horizon==120].round(2).to_string(index=False))
print(a[(a.lo>0)|(a.hi<0)][['E','horizon','delta']])
e.groupby(['event','year'])[['prior15','gross120','net120','ctrl120','early']].mean().to_csv(R/'annual.csv')

