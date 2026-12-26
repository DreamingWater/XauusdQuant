from pathlib import Path
import numpy as np,pandas as pd
R=Path(__file__).resolve().parent
d=pd.read_csv(R/'signals.csv',parse_dates=['time']);u=np.load(R/'grid.npz');z=pd.read_csv(R/'nodes.csv')
assert len(d)==d.id.nunique()==12395 and d.year.between(2016,2025).all()
assert set(d.id[d.focus])==set(pd.read_csv(R.parent/'v69/positive.csv').id)
b=d[d.status=='test'];assert z.groupby('id').size().eq(8).all()
assert (d['asof'].pipe(pd.to_datetime)<d.time).all()
assert np.isfinite(z[['valueAvg','winAvg','failAvg','valueTick']]).all().all()
t=z[z.valueAvg< -2].groupby('id').minute.min().reindex(b.id).fillna(120)
assert np.array_equal(t,b.AvgMin)
assert np.allclose(u['y'][b.id,t.astype(int)//5],b.Avg)
q=pd.read_parquet(R.parent/'r7_run/grid.parquet')
def quote(j):
 x=q.reindex(b.time+pd.to_timedelta(j,unit='m')+pd.Timedelta(seconds=1))
 return x.ask.to_numpy(),x.bid.to_numpy()
a,c=quote(0)
for j,v in [(120,b.base),(t.values,b.Avg)]:
 k,l=quote(j)
 assert np.allclose(np.where(b.side==1,l-a,c-k)*20000/(a+c)-3,v)
s=pd.read_csv(R/'scores.csv')
assert np.allclose(s[s.rule=='Avg'].iloc[0]['mean'],b.Avg.mean())
print('OK',len(b),len(z),d.focus.sum(),(s.lo>0).sum())
print(s[(s.rule=='base')| (s.rule=='Avg')][['group','rule','mean','stress','tail']].round(3))
