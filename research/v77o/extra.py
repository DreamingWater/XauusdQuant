import sys
from pathlib import Path
O=Path(__file__).resolve().parent;P=O.parent
sys.path.insert(0,str(P/'v77g'))
from current_guard import guard
import pandas as pd,numpy as np,base64
from PIL import Image,ImageDraw,ImageFont
guard()
def read(k):return pd.read_csv(O/(k+'.csv'))
x=pd.concat([pd.read_csv(k).query("delay==1000 and tag in ['approach','pierce']") for k in sorted(O.glob('20??-??.csv'))])
q=x[x.tag=='approach'].sort_values(['D','S'],ascending=[True,False])
def take(q):
 last=0;ids=[]
 for h in q.itertuples():
  if h.D>last:ids.append(h.Index);last=h.exit
 return q.loc[ids]
print(take(q).net.mean())
z=x[x.tag=='pierce'].merge(read('paths'),on=['snap','S'])
g=take(z[(z.S==1)&(z.br-z.touch<=60000)].sort_values('D'))
g['paid']=g.net+g.fee
v=g.groupby(pd.to_datetime(g.D,unit='ms').dt.year)[['gross','paid','net']].mean()
print(len(g),g[['gross','paid','net']].mean(),v)
v.to_csv(O/'support.csv')
