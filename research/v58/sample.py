from pathlib import Path
import numpy as np,pandas as pd
from PIL import Image,ImageDraw
R=Path(__file__).parent
def read(n):
 x=pd.read_parquet(R.parent/f'bars_checked/train_2016_2025/M{n}.parquet',filters=[('timestamp','>=',pd.Timestamp('2022-04-01',tz='UTC')),('timestamp','<',pd.Timestamp('2022-07-01',tz='UTC'))])
 x=x[x.full_minutes&x.in_23h_window&~x.ambiguous_close&~x.ambiguous_open].set_index('available_utc')
 assert x.index.is_unique and x.index.is_monotonic_increasing
 return pd.DataFrame({k:(x['bid_'+k]+x['ask_'+k])/2 for k in ['open','high','low','close']})
a,b=read(5),read(15)
rng=np.random.default_rng(581)
old=pd.to_datetime(pd.read_csv(R.parent/'v57_blind/key.csv').utc)
ts=[]
for m in [4,5,6]:
 T=b.index[(b.index.month==m)&(b.index.hour>=8)&(b.index.hour<20)&(b.index.minute==0)]
 q=[]
 for z in rng.permutation(T):
  if min(abs(old-z))<pd.Timedelta(hours=1):continue
  if any(abs(z-v)<pd.Timedelta(hours=3) for v in q):continue
  if any(len(x.loc[z-pd.Timedelta(hours=8):z])!=n for x,n in [(a,97),(b,33)]):continue
  q.append(z)
  if len(q)==50:break
 print(m,len(q));ts+=q
assert len(ts)==150
T=pd.DatetimeIndex(ts);A=np.stack([a.loc[:z].tail(49).values for z in T]);B=np.stack([b.loc[:z].tail(33).values for z in T])
orders=np.stack([rng.permutation(150) for _ in range(2)])
np.savez(R/'data.npz',A=A,B=B,T=T.asi8,orders=orders)
for s,order in enumerate(orders):
 for l in range(5):
  im=Image.new('RGB',(1350,1020),'white');g=ImageDraw.Draw(im)
  for i,u in enumerate(order[l*30:l*30+30]):
   X=i%5*270;Y=i//5*170
   g.rectangle((X,Y,X+269,Y+169),outline='#aaa')
   g.text((X+2,Y+5),str(i+1),fill='black')
   for j,w in enumerate([B[u,-32:],A[u,-12:]]):
    q=Y+77+j*83-70*(w-w.min())/np.ptp(w)
    for h,(o,hi,lo,c) in enumerate(q):
     x=X+21+(h+.5)*244/len(q);col=('#007b88' if not s else '#335ac1') if c<o else '#cf3851'
     g.line((x,hi,x,lo),fill=col,width=1 if not j else 2)
     g.line((x,o,x,c+(.6 if c>=o else -.6)),fill=col,width=5 if not j else 11)
  im.save(R/f'{s}{l}.png')
