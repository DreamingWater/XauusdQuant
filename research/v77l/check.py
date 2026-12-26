from pathlib import Path
import pandas as pd,numpy as np,sys,zipfile
O=Path(__file__).resolve().parent
sys.path.insert(0,str(O.parent/'v77g'))
from current_guard import guard
guard()
a=pd.read_csv(O/'nav.csv');s=pd.read_csv(O/'summary.csv')
assert len(s)==42 and sum(s.net>0)==2
for r in s.itertuples():
 g=a[(a.h==r.h)&(a.tag==r.tag)&(a.sizeRule==r.rule)]
 assert len(g)==r.n and (g.decision.values[1:]>g.exit.values[:-1]).all()
 v=np.r_[1e5,1e5+((g.side*g.move-g.half-g.fee)*g.qty).cumsum()]
 assert np.allclose(v[1:],g.nav,rtol=0,atol=1e-6) and abs(v[-1]-1e5-r.net)<1e-6 and abs((np.maximum.accumulate(v)-v).max()-r.dd)<1e-6
 assert abs((g.zero-g.bp*r.breakBP).sum())<1e-6
l=pd.read_csv(O/'latency.csv')
assert len(l)==189 and (O/'report.html').read_text(encoding='utf8').count('data:image/png')==2
files=[f for f in O.iterdir() if f.suffix in ['.py','.html','.png','.csv','.txt'] and not f.name.startswith('20') and 'small' not in f.name]
dst=O/'XAUUSD_V77L.zip'
with zipfile.ZipFile(dst,'x',zipfile.ZIP_DEFLATED) as z:
 for f in files:z.write(f,f.name)
with zipfile.ZipFile(dst) as z:assert z.testzip() is None and all(z.read(f.name)==f.read_bytes() for f in files)
guard()
print('OK',len(files),len(a),dst.stat().st_size)
