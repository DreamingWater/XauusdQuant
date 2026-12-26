import sys
from pathlib import Path
O=Path(__file__).resolve().parent;P=O.parent
sys.path.insert(0,str(P/'v77g'))
from current_guard import guard
import pandas as pd,numpy as np,base64
from PIL import Image,ImageDraw,ImageFont
guard()
def read(k):return pd.read_csv(O/(k+'.csv'))
a=pd.read_parquet(O/'nav.parquet');s=read('summary').set_index(['w','tag','n','delay'])
assert len(s)==a.groupby(['w','tag','n','delay']).ngroups
for k,g in a.groupby(['w','tag','n','delay']):
 h=s.loc[k];v=1e5+(g.close-g.price-g.fee).cumsum()
 assert len(g)==h['size'] and np.allclose(v,g.nav,rtol=0,atol=1e-6) and np.isclose((v.cummax().clip(lower=1e5)-v).max(),h.dd) and np.isclose(v.iloc[-1]-1e5,h.net)
 assert (g.D>g.exit.shift().fillna(0)).all()
e=read('events').query("w>0")
assert (e['drop']>=1.5*e.atr*np.sqrt(e.w/300)-1e-8).all()
assert (e.full.lt(0)|((e.half>=0)&(e.half<=e.full))).all()
assert (e.D%3600000<=1800000).all()
assert (e.year.between(2016,2025)).all()
scores=read('scores')
assert scores[scores.L.notna()].year.min()==2024 and scores[scores.long5.notna()].year.min()==2022
assert (scores['asof'].fillna(0)<=scores.D).all()
h=(O/'draft.html').read_text(encoding='utf8').replace('__FINDINGS__',(O/'findings.txt').read_text(encoding='utf-8-sig'))
h=h.replace('<h2>01',read('cross').round(3).to_html(index=False)+'<h2>01')
assert h.count('data:image/png')==2 and '__FINDINGS__' not in h and '>NaN<' not in h
(O/'report.html').write_text(h,encoding='utf8')
guard()
from zipfile import ZipFile,ZIP_DEFLATED,ZIP_STORED
with ZipFile(O/'V77Q.zip','w',ZIP_DEFLATED,compresslevel=1) as z:
 for f in O.iterdir():
  if f.suffix in ['.py','.csv','.txt'] or f.name in ['report.html','equity.png','cases.png']:z.write(f,f.name)
  if f.suffix=='.parquet' and not f.name.startswith('20'):z.write(f,f.name,compress_type=ZIP_STORED)
with ZipFile(O/'V77Q.zip') as z:assert z.testzip() is None
print('PASS',len(a),len(s),len(e),(O/'V77Q.zip').stat().st_size)
guard()

