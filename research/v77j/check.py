from pathlib import Path
import sys,pandas as pd,numpy as np,zipfile
O=Path(__file__).resolve().parent
sys.path.insert(0,str(O.parent/'v77g'))
from current_guard import guard
guard()
a=pd.read_csv(O/'accounts.csv');n=pd.read_csv(O/'nav.csv');p=pd.read_csv(O/'predictions.csv')
assert len(a)==48 and len(p)==1869*3 and p.year.between(2020,2025).all()
for r in a.itertuples():
 g=n[(n.model==r.model)&(n.h==r.h)&(n.target==r.target)&(n.delay==r.delay)]
 assert len(g)==r.n and (g.decision.values[1:]>g.exit.values[:-1]).all()
 v=np.r_[1e5,1e5+g['bracket' if r.target=='stop' else 'timed'].cumsum()]
 assert np.allclose(v[1:],g.nav,atol=1e-6,rtol=0) and abs(v[-1]-1e5-r.net)<1e-6
 if len(g):assert abs((np.maximum.accumulate(v)-v).max()-r.dd)<1e-6
assert (O/'report.html').read_text(encoding='utf8').count('data:image/png')==2
files=[f for f in O.iterdir() if f.suffix in ['.py','.html','.png','.csv','.txt'] and not f.name.startswith('20') and 'small' not in f.name and f.name!='draft.html']
dest=O/'XAUUSD_V77J.zip'
with zipfile.ZipFile(dest,'x',zipfile.ZIP_DEFLATED) as z:
 for f in files:z.write(f,f.name)
with zipfile.ZipFile(dest) as z:assert z.testzip() is None and all(z.read(f.name)==f.read_bytes() for f in files)
guard()
print('OK',len(files),dest.stat().st_size)
