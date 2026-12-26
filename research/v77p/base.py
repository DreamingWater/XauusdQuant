import sys
from pathlib import Path
O=Path(__file__).resolve().parent;P=O.parent
sys.path.insert(0,str(P/'v77g'))
from current_guard import guard
import pandas as pd,numpy as np,base64
from PIL import Image,ImageDraw,ImageFont
guard()
def read(k):return pd.read_csv(O/(k+'.csv'))
files=sorted(O.glob('20??-??.csv'));assert len(files)==120
events=[];trades=[];cnt=0
for f in files:
 e=pd.read_csv(O/('p'+f.name));u=pd.read_csv(f)
 assert len(u)==10*len(e)
 e['id']=np.arange(len(e))+cnt;u['id']+=cnt;cnt+=len(e)
 events.append(e);trades.append(u)
e=pd.concat(events,ignore_index=True)
e['year']=pd.to_datetime(e.D,unit='ms').dt.year
assert e.year.between(2016,2025).all()
e['slot']=e.snap//3600000%24
e['fast']=e.secs.between(0,60)
e['rate']=e.spread/e.atr
e.to_csv(O/'events.csv',index=False)
u=pd.concat(trades,ignore_index=True)
assert not u.duplicated(['id','n','delay']).any()
assert np.allclose(u.net,u.close-u.price-u.fee) and (u.exit>u.entry).all()
assert (u.entry.values>e.D.values[u.id]+u.delay.values).all()
u['paid']=u.net+u.fee
u.to_csv(O/'trades.csv',index=False)
print(e.groupby(['kind','fast']).size())
guard()
