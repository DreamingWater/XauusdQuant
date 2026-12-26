from pathlib import Path
import sys,zipfile,pandas as pd,numpy as np
O=Path(__file__).resolve().parent
sys.path.insert(0,str(O.parent/'v77g'))
from current_guard import guard
guard()
a=pd.read_csv(O/'nav.csv');s=pd.read_csv(O/'summary.csv')
assert len(s)==66 and s.net.lt(0).all()
for r in s.itertuples():
 g=a[(a.h==r.h)&(a.tag==r.tag)&(a.delay==r.delay)]
 assert len(g)==r.n and (g.decision.values[1:]>g.exit.values[:-1]).all()
 v=np.r_[1e5,1e5+(g.move*g.trade-g.half-g.fee).cumsum()]
 assert np.allclose(v[1:],g.nav,rtol=0,atol=1e-6) and abs(v[-1]-1e5-r.net)<1e-6 and abs((np.maximum.accumulate(v)-v).max()-r.dd)<1e-6
assert (O/'report.html').read_text(encoding='utf8').count('data:image/png')==2
files=[f for f in O.iterdir() if f.suffix in ['.py','.html','.png','.csv','.txt'] and not f.name.startswith('20') and 'small' not in f.name and f.name!='draft.html']
dest=O/'XAUUSD_V77K.zip'
with zipfile.ZipFile(dest,'x',zipfile.ZIP_DEFLATED) as z:
 for f in files:z.write(f,f.name)
with zipfile.ZipFile(dest) as z:assert z.testzip() is None and all(z.read(f.name)==f.read_bytes() for f in files)
guard()
print(len(a),len(files),dest.stat().st_size)
