import sys
from pathlib import Path
O=Path(__file__).resolve().parent;P=O.parent
sys.path.insert(0,str(P/'v77g'))
from current_guard import guard
import pandas as pd,numpy as np,base64
from PIL import Image,ImageDraw,ImageFont
guard()
def read(k):return pd.read_csv(O/(k+'.csv'))
a=read('nav');s=read('summary').set_index(['tag','n','delay'])
assert len(s)==a.groupby(['tag','n','delay']).ngroups
for k,g in a.groupby(['tag','n','delay']):
 h=s.loc[k];v=1e5+(g.close-g.price-g.fee).cumsum()
 assert len(g)==h['size'] and np.allclose(v,g.nav,rtol=0,atol=1e-6) and np.isclose((v.cummax().clip(lower=1e5)-v).max(),h.dd) and np.isclose(v.iloc[-1]-1e5,h.net)
 assert (g.D>g.exit.shift().fillna(0)).all()
old=pd.concat([pd.read_csv(f) for f in sorted((P/'v77o').glob('20??-??.csv'))]).query("tag=='pierce' and delay==1000 and S==1")
p=pd.read_csv(P/'v77o/paths.csv').query('S==1 and br>0 and br-touch<=60000')
old=old[old.D.isin(p.br)]
last=0;keep=[]
for h in old.sort_values('D').itertuples():
 if h.D>last:keep.append(h.D);last=h.exit
old=old[old.D.isin(keep)];assert len(old)==8718
g=a.query("tag=='real' and delay==1000 and n==30")
m=g.merge(old,on='D',validate='1:1')
print(len(s),len(a),len(old),len(g),len(m))
for col in ['close','price','net','entry','exit']:assert np.allclose(m[col+'_x'],m[col+'_y'],rtol=0,atol=1e-7)
print(old[~old.D.isin(g.D)].D.apply(lambda t:pd.to_datetime(t,unit='ms')))
print(s.loc[('real',30,1000)])
print(s.loc[('turn2025',120,1000)])
guard()

