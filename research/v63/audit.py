from pathlib import Path
import numpy as np,pandas as pd
R=Path(__file__).resolve().parent;z=np.load(R/'data.npz')
h=pd.read_csv(R/'H1.csv',index_col=0,parse_dates=True)
x=pd.read_parquet(R.parent/'bars_checked/train_2016_2025/M5.parquet')
x=x[x.full_minutes&x.in_23h_window&~x.ambiguous_open&~x.ambiguous_close]
i=x.index.get_indexer(h.index);assert min(i)>=0
assert ((x.index[i+11]-h.index)==pd.Timedelta(minutes=55)).all()
for k in h.columns:
 u=(x['bid_'+k]+x['ask_'+k]).to_numpy()[i[:,None]+np.arange(12)]/2
 q={'open':u[:,0],'close':u[:,-1],'high':u.max(1),'low':u.min(1)}[k]
 assert np.allclose(q,h[k],rtol=0,atol=1e-8)
D=z['D'];assert np.allclose(D[np.isfinite(D[:,:,0])],h.to_numpy())
assert np.all(z['T']==(pd.DatetimeIndex(z['dates'][z['idx'][:,-1]])+pd.Timedelta(hours=17)).tz_localize('America/New_York').tz_convert('UTC').asi8)
assert np.all(z['T'][1:]>z['T'][:-1])
old=np.load(R.parent/'v60/batch.npz')['ts']
restored=~np.isin((h.index+pd.Timedelta(hours=1)).asi8,old)
print(len(h),restored.sum(),pd.Series(h.index[restored].tz_convert('America/New_York').hour).value_counts())
print('Hour slots',np.isfinite(D[z['idx'][z['a']],:,0]).sum((1,2)).min(),np.isfinite(D[z['idx'][z['a']],:,0]).sum((1,2)).max())
