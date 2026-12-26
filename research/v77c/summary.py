from pathlib import Path
import pandas as pd,numpy as np,sys,msvcrt,hashlib
R=Path(__file__).resolve().parent
sys.path.insert(0,str(R.parent/'factor_deep3'))
from guard import guard
guard()
lock=open(R/'tick.lock','a+b');msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
def check():
 assert pd.Timestamp.now(tz='UTC')<pd.Timestamp('2026-12-19 21:30Z')
check()
assert hashlib.sha256((R/'candidate.csv').read_bytes()).hexdigest()=='0e4102a45e7c5776e6d94028fff3344568b7d95655b9fb2cf6b00f345620141b'
d=pd.read_csv(R/'audit.csv')
x=pd.concat([pd.read_csv(R/f'exit-{y}-{m:02}.csv') for y in range(2021,2026) for m in range(1,13)],ignore_index=True)
assert len(x)==42714 and not x.duplicated(['uid','h','rule']).any()
x=x.merge(d[['uid','h','side','result','year','lrBuySell','gbBuySell','time']],on=['uid','h'],validate='m:1').sort_values('entered')
assert (x.entered<x.exited).all() and len(x)==42714
assert np.allclose(x.query("rule=='T60'").net,x.query("rule=='T60'").result)
x['day']=x.time.str[:10]
x['delta']=x.net-x.result
x['win']=x.net>0
a=pd.concat([x.assign(model='all'),x[x.lrBuySell].assign(model='lr'),x[x.gbBuySell].assign(model='gb')])
keys=['model','side','h','rule']
a.groupby(keys+['year']).agg(n=('net','size'),days=('day','nunique'),avg=('net','mean'),win=('win','mean'),delta=('delta','mean')).to_csv(R/'exitYears.csv',mode='x')
rng=np.random.default_rng(77)
rows=[]
for k,g in a.groupby(keys):
 check()
 w=g.groupby(pd.to_datetime(g.day).dt.to_period('W')).net.agg(['sum','size']).to_numpy()
 sims=[]
 for j in range(20):
  z=w[rng.integers(len(w),size=(500,len(w)))].sum(axis=1)
  sims.extend(z[:,0]/z[:,1])
 v=g.net
 keep=[];last=-1
 for r in g.itertuples():
  if r.entered>last:keep.append(r.net);last=r.exited
 eq=np.r_[0,v.cumsum()]
 rows.append([*k,len(g),g.day.nunique(),v.mean(),v.median(),g.win.mean(),g.delta.mean(),*np.quantile(sims,[.025,.975]),v.clip(*v.quantile([.01,.99])).mean(),v.min(),v.max(),(np.maximum.accumulate(eq)-eq).max(),len(keep),np.mean(keep),(g.groupby('year').net.mean()>0).sum()])
s=pd.DataFrame(rows,columns=keys+' n days avg median win delta lo hi winsor worst best dd sequentialN sequentialAvg positiveYears'.split())
s.to_csv(R/'exitStats.csv',index=False,mode='x')
print(s.query("h==60 and side==1 and model=='all'")[['rule','avg','lo','hi','positiveYears']].round(2))
print('positive lower bounds',sum(s.lo>0))
