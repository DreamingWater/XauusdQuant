import sys
from pathlib import Path
O=Path(__file__).resolve().parent;P=O.parent
sys.path.insert(0,str(P/'v77g'))
from current_guard import guard
import pandas as pd,numpy as np,base64
from PIL import Image,ImageDraw,ImageFont
guard()
def read(k):return pd.read_csv(O/(k+'.csv'))
files=sorted(O.glob('20??-??.parquet'));assert len(files)==120
es=[];tr=[];cnt=0
for file in files:
 d=pd.read_parquet(file)
 assert len(d)%10==0 and (d.entry>d.D+d.delay).all() and (d.exit>d.entry).all()
 assert np.allclose(d.net,d.close-d.price-d.fee)
 d['id']=np.arange(len(d))//10+cnt
 assert d.groupby('id').D.nunique().max()==1 and not d.duplicated(['id','n','delay']).any()
 e=d.iloc[::10].copy();e=e[list(e.columns[:13])+['id']]
 cnt+=len(e);es.append(e)
 tr.append(d[['id','delay','n','entry','exit','price','close','gross','fee','net','lag']])
e=pd.concat(es,ignore_index=True)
e['snap']=e.D//3600000
e['year']=pd.to_datetime(e.D,unit='ms').dt.year
assert e.year.between(2016,2025).all() and not e.duplicated(['snap','w']).any()
e['dev']=(e.mu-e.mid)/e.atr
e['slow']=4*e['tail']<e['drop']
e['speed']=e['drop']/e.w.replace(0,60)*60/e.atr
e['rate']=e.spread/e.atr
e.to_csv(O/'events.csv',index=False)
pd.concat(tr,ignore_index=True).to_parquet(O/'trades.parquet',index=False)
print(e.groupby('w').size(),e.peak.isna().sum())
guard()
