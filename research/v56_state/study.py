from pathlib import Path
import pandas as pd,numpy as np
R=Path(__file__).resolve().parent
x=pd.read_parquet(R.parent/'bars_checked/train_2016_2025/M1.parquet',columns=['available_utc','bid_close','ask_close','full_minutes','in_23h_window','ambiguous_close'])
assert x.index.is_unique and x.index.is_monotonic_increasing and (x.available_utc==x.index+pd.Timedelta('1min')).all() and x.index.year.max()==2025
x=x[x.full_minutes & x.in_23h_window & ~x.ambiguous_close]
p=((x.bid_close+x.ask_close)/2).to_numpy()
t=pd.DatetimeIndex(x.available_utc)
assert np.isfinite(p).all()
def window(i,n):
 return p[i[:,None]+np.arange(-n,1)]
def classify(a,k=1):
 d=np.diff(a); net=a[:,-1]-a[:,0]
 span=np.ptp(a,axis=1); q=np.sqrt((d*d).sum(1))
 z=net/np.maximum(q,1e-9); r=abs(net)/np.maximum(span,1e-9)
 return np.select([(abs(z)<=.65*k)&(r<=.45*k)&(span>0),(z>=1.15/k)&(r>=.65/k),(z<=-1.15/k)&(r>=.65/k)],['R','U','D'],'?')
rows=[]
for h in (10,20,30):
 i=np.flatnonzero(t.minute%h==0)
 i=i[(i>=60)&(i+h<len(p))]
 i=i[(t[i+h]-t[i-60]==pd.Timedelta(minutes=60+h))&(t[i+h].year==t[i-60].year)]
 T=t[i]; a=window(i,30); f=window(i+h,h)
 bb=lambda a:4*a.std(1)/a.mean(1)
 b=bb(a[:,-20:])/np.maximum(bb(a[:,-25:-5]),1e-10)
 hist=window(i,60)
 vol=np.ptp(a,axis=1)
 g=pd.DataFrame(dict(time=T,day=T.strftime('%Y%m%d').astype(int),year=T.year,block=T.year*10000+T.month*100+T.hour,
 box=(f.max(1)<=a.max(1))&(f.min(1)>=a.min(1)),quiet=np.ptp(f,axis=1)<=vol*.5))
 for n in (5,15,30,60):g[str(n)]=classify(hist[:,-n-1:])
 for k in ([1,.9,1.1] if h==10 else [1]):
  s=classify(a,k); y=classify(f,k)
  g['current']=s;g['future']=y
  if k==1:
   g['bb']=np.select([b<.8,b>1.2],['contract','expand'],'stable')
   if h==10:g.to_csv(R/'events.csv.gz',index=False)
  for target in ['R','U','D','?','box','quiet']:
   v=g[target].astype(float) if target in ('box','quiet') else pd.Series((y==target).astype(float))
   base=v.groupby(g.block).transform('mean')
   def stat(name,m,period='all'):
    j=np.flatnonzero(m)
    if not len(j):return
    u=v.values[j];e=base.values[j];delta=u-e
    day=np.unique(g.day.values[j],return_inverse=True)[1]
    se=np.linalg.norm(np.bincount(day,weights=delta-delta.mean()))/len(j)
    rows.append([h,k,period,name,target,len(j),100*m.mean(),100*u.mean(),100*e.mean(),100*delta.mean(),196*se])
   for c in 'RUD?':
    m=s==c
    stat(c,m)
    if target==c or (c=='R' and target in ['box','quiet']):
     if h==10 and k==1:
      for yr in range(2016,2026):stat(c,m&(T.year==yr),yr)
      for n in ['5','15','60']:stat(c+n,m&(g[n].values==c))
      for l in ['contract','stable','expand']:stat(c+l,m&(g.bb.values==l))
      for n in ['5','15','60']:stat('only'+n+c,g[n].values==c)
pd.DataFrame(rows,columns='h k period state target count pct rate baseline lift margin'.split()).round(4).to_csv(R/'results.csv',index=False)
