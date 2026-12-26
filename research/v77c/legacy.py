from pathlib import Path
import pandas as pd,numpy as np,msvcrt,sys,hashlib
R=Path(__file__).resolve().parent
sys.path.insert(0,str(R.parent/'factor_deep3'))
from guard import guard
guard()
lock=open(R/'tick.lock','a+b');msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
assert pd.Timestamp.now(tz='UTC')<pd.Timestamp('2026-12-19 21:30Z')
assert hashlib.sha256((R/'candidate.csv').read_bytes()).hexdigest()=='0e4102a45e7c5776e6d94028fff3344568b7d95655b9fb2cf6b00f345620141b'
d=pd.read_csv(R/'audit.csv',parse_dates=['time','utc']).query('year==2025').copy()
z=np.load(R.parent/'v76/dense.npz')
i=pd.DatetimeIndex(pd.to_datetime(z['T'],utc=True)).get_indexer(d.time)
assert min(i)>=0
for k in ['L','B']:assert np.array_equal(z[k][i].argmax(1),d[k])
l=pd.read_csv(R.parent/'v64/all.csv',parse_dates=['utc']).sort_values('utc')
assert l.utc.dt.year.max()<=2025
m=pd.merge_asof(d[['time']].sort_values('time'),l,on='time') if False else pd.merge_asof(d[['time']].sort_values('time'),l,left_on='time',right_on='utc',tolerance=pd.Timedelta(hours=90))
for k in ['mirrorF5','mirrorF20']:assert np.allclose(m[k],d.sort_values('time')[k],equal_nan=True)
assert (d.time<=pd.to_datetime(d.decision,unit='ms',utc=True)).all()
print(len(d),d.utc.isna().sum(),(d.time-d.utc).max())
a=pd.concat([d.assign(rule='all')]+[d[d[k]].assign(rule=k) for k in ['short','long','both','joint','lrBuySell','gbBuySell']])
a['win']=a.result.gt(0)
s=a.groupby(['h','side','rule']).agg(n=('uid','size'),meanBp=('result','mean'),median=('result','median'),win=('win','mean'))
print(s.loc[60,1])
s.to_csv(R/'legacy25.csv',mode='x')
