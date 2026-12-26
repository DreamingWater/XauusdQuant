import sys
from pathlib import Path
O=Path(__file__).resolve().parent;P=O.parent
sys.path.insert(0,str(P/'v77g'))
from current_guard import guard
import pandas as pd,numpy as np,base64
from PIL import Image,ImageDraw,ImageFont
guard()
def read(k):return pd.read_csv(O/(k+'.csv'))
from zipfile import ZipFile,ZIP_DEFLATED
s=read('summary')
a=read('nav')
assert len(s)==24
for r in s.itertuples():
 g=a[(a.tag==r.tag)&(a.delay==r.delay)]
 v=100000+((g.close-g.price)*g.side-g.fee).cumsum()
 assert len(g)==r.n and np.allclose(g.nav,v,rtol=0,atol=1e-6) and np.isclose(v.iloc[-1]-100000,r.net)
 assert np.isclose((v.cummax().clip(lower=100000)-v).max(),r.dd)
 assert (g.entry>g.exit.shift().fillna(0)).all()
 assert set(g.year)==set(range(2016,2026))
p=read('paths')
assert not p.duplicated(['snap','S']).any()
for key,field in [('approach','snap'),('push','touch'),('pierce','br'),('recover','br'),('early','bounce'),('bounce','bounce'),('post30','back')]:
 z=a[a.tag==key].merge(p,on=['snap','S'],validate='m:1')
 assert (z.D==z[field]).all()
 assert len(p[p[field]>0])==read('signals').set_index('tag').loc[key,'n']
assert len(list(O.glob('20??-??.csv')))==120
h=(O/'draft.html').read_text(encoding='utf8').replace('__FINDINGS__',(O/'findings.txt').read_text(encoding='utf-8-sig'))
assert h.count('data:image/png')==2 and '__FINDINGS__' not in h and '>NaN<' not in h
(O/'report.html').write_text(h,encoding='utf8')
guard()
with ZipFile(O/'V77O.zip','w',ZIP_DEFLATED,compresslevel=1) as z:
 for f in O.iterdir():
  if f.suffix in ['.py','.txt','.csv'] or f.name in ['report.html','equity.png','cases.png']:z.write(f,f.name)
with ZipFile(O/'V77O.zip') as z:assert z.testzip() is None
print('PASS',len(p),len(a),(O/'V77O.zip').stat().st_size)
guard()

