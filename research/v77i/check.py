from pathlib import Path
import sys,zipfile,numpy as np,pandas as pd
O=Path(__file__).resolve().parent
sys.path.insert(0,str(O.parent/'v77g'))
from current_guard import guard
guard()
a=pd.read_csv(O/'accounts.csv');n=pd.read_csv(O/'nav.csv');p=pd.read_csv(O/'paths.csv')
assert len(a)==42 and a.net.lt(0).all() and len(p)==16404
for r in a.itertuples():
 g=n[(n.tag==r.tag)&(n.h==r.h)&(n.delay==r.delay)].merge(p[['uid','h','delay','price','close','cost','side','decision','leave']],on=['uid','h','delay'],validate='1:1')
 assert (g.decision.values[1:]>g.leave.values[:-1]).all()
 v=np.r_[1e5,1e5+((g.close-g.price)*g.side-g.cost).cumsum()]
 assert np.allclose(v[1:],g.nav,rtol=0,atol=1e-6) and abs(v[-1]-1e5-r.net)<1e-6 and abs((np.maximum.accumulate(v)-v).max()-r.dd)<1e-6
assert (O/'report.html').read_text(encoding='utf8').count('data:image/png')==2
files=[f for f in O.iterdir() if f.suffix in ['.py','.html','.png','.csv'] and not f.name.startswith('20') and 'small' not in f.name]
dest=O/'XAUUSD_V77I.zip'
with zipfile.ZipFile(dest,'x',zipfile.ZIP_DEFLATED) as z:
 for f in files:z.write(f,f.name)
with zipfile.ZipFile(dest) as z:assert z.testzip() is None and all(z.read(f.name)==f.read_bytes() for f in files)
guard()
print('OK',len(files),dest.stat().st_size)
