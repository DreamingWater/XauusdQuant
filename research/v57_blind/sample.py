import pandas as pd,numpy as np
from PIL import Image,ImageDraw
from pathlib import Path
R=Path(__file__).parent
def read(n):
 x=pd.read_parquet(R.parent/f'bars_checked/train_2016_2025/M{n}.parquet',filters=[('timestamp','>=',pd.Timestamp('2022-04-01',tz='UTC')),('timestamp','<',pd.Timestamp('2022-07-01',tz='UTC'))])
 return x[x.full_minutes&x.in_23h_window].set_index('available_utc')
a,b=read(5),read(15)
rng=np.random.default_rng(127);items=[]
for m in [4,5,6]:
 t=a.index.intersection(b.index);t=t[(t.month==m)&(t.hour>=9)&(t.hour<21)]
 days=rng.permutation(t.normalize().unique())
 k=0
 for day in days:
  z=rng.choice(t[t.normalize()==day])
  q=[x.loc[:z].tail(n) for x,n in [(b,32),(a,12)]]
  if any(len(x)!=n or z-x.index[0]!=pd.Timedelta(minutes=(n-1)*h) for x,n,h in zip(q,[32,12],[15,5])):continue
  items.append((z,q));k+=1
  if k==4:break
assert len(items)==12
rng.shuffle(items)
im=Image.new('RGB',(1200,880),'white');g=ImageDraw.Draw(im)
for i,(z,q) in enumerate(items):
 X=i%3*400;Y=i//3*220
 g.rectangle((X,Y,X+399,Y+219),outline='#aaa')
 for j,x in enumerate(q):
  o,h,l,c=[x['bid_'+f].values for f in ['open','high','low','close']]
  v=lambda u:Y+99+j*106-88*(u-l.min())/(h.max()-l.min())
  g.text((X+4,Y+8+j*106),str(i+1)+'\nM'+str([15,5][j]),fill='black')
  for r in range(len(c)):
   xx=X+40+(r+.5)*350/len(c);col='#008371' if c[r]>o[r] else '#d33c50'
   g.line((xx,v(h[r]),xx,v(l[r])),fill=col,width=2)
   g.line((xx,v(o[r]),xx,v(c[r])),fill=col,width=[7,14][j])
im.save(R/'blind.png')
pd.DataFrame({'id':range(1,13),'utc':[z for z,q in items]}).to_csv(R/'key.csv',index=False)
