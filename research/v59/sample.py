from pathlib import Path
import numpy as np,pandas as pd
from PIL import Image,ImageDraw
R=Path(__file__).parent
def read(n):
 x=pd.read_parquet(R.parent/f'bars_checked/train_2016_2025/M{n}.parquet',filters=[('timestamp','>=',pd.Timestamp('2021-01-01',tz='UTC')),('timestamp','<',pd.Timestamp('2026-01-01',tz='UTC'))])
 x=x[x.full_minutes&x.in_23h_window&~x.ambiguous_close&~x.ambiguous_open].set_index('available_utc')
 assert x.index.is_unique and x.index.is_monotonic_increasing
 return pd.DataFrame({k:(x['bid_'+k]+x['ask_'+k])/2 for k in ['open','high','low','close']})
a,b=read(5),read(15)
a,b=read(5),read(15)
rng=np.random.default_rng(591)
old=pd.to_datetime(pd.read_csv(R.parent/'v58/labels.csv').utc)
ts=[]
for year in range(2021,2026):
 T=b.index[(b.index.year==year)&(b.index.hour>=8)&(b.index.hour<=20)&(b.index.minute==0)]
 q={}
 for z in rng.permutation(T):
  if z.date() in q or (year==2022 and min(abs(old-z))<pd.Timedelta(hours=8)):continue
  if any(len(x.loc[z-pd.Timedelta(hours=8):z+pd.Timedelta(minutes=30)])!=n for x,n in [(a,103),(b,35)]):continue
  q[z.date()]=z
  if len(q)==200:break
 print(year,len(q));ts+=list(q.values())
assert len(ts)==1000
T=pd.DatetimeIndex(ts);A=np.stack([a.loc[:z].tail(49).values for z in T]);B=np.stack([b.loc[:z].tail(33).values for z in T])
orders=np.stack([rng.permutation(len(T)) for _ in range(2)])
np.savez(R/'data.npz',A=A,B=B,T=T.asi8,orders=orders)
np.save(R/'after.npy',a.loc[T+pd.Timedelta(minutes=30),'close'].values)
for s,o in enumerate(orders):
 for page in range(10):
  im=Image.new('RGB',(900,560),'white');g=ImageDraw.Draw(im)
  for j,u in enumerate(o[100*page:100*page+100]):
   x=j%10*90;y=j//10*56
   g.rectangle((x,y,x+89,y+55),outline='#c6c9d0',fill='#f2f5fa' if (j//10+j%10)%2 else 'white')
   for k,w in enumerate([B[u,-32:],A[u,-12:]]):
    p=np.r_[w[0,0],w[:,3]]
    g.line(list(zip(np.linspace(x+4,x+85,len(p)),y+24+k*27-20*(p-p.min())/np.ptp(p))),fill=(['#103866','#00776e'] if s==0 else ['#602877','#273e66'])[k],width=2)
  im.save(R/f'{s}{page}.png')
