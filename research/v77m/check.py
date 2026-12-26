from pathlib import Path
import sys,pandas as pd,numpy as np,zipfile
O=Path(__file__).resolve().parent
sys.path.insert(0,str(O.parent/'v77g'))
from current_guard import guard
guard()
s=pd.read_csv(O/'summary.csv');a=pd.read_csv(O/'nav.csv')
for r in s.itertuples():
 g=a[(a.stage==r.stage)&(a.group==r.group)&(a.delay==r.delay)&(a.side==r.side)]
 assert len(g)==r.n and (g.D.values[1:]>g.exit.values[:-1]).all()
 v=np.r_[1e5,1e5+(g.side*(g.close-g.price)-g.fee).cumsum()]
 assert np.allclose(v[1:],g.nav,rtol=0,atol=1e-6) and abs(v[-1]-1e5-r.net)<1e-6 and abs((np.maximum.accumulate(v)-v).max()-r.dd)<1e-6
d=pd.read_csv(O/'paths.csv')
for lag,g in pd.read_csv(O/'delayed.csv').groupby('delay'):
 p=d[d.delay==lag].pivot(index='uid',columns='stage',values='D').loc[g.uid]
 assert len(g)==50 and (g.D.values==p[['wait15','false']].max(axis=1).values).all()
 assert (g.D.values[1:]>g.exit.values[:-1]).all()
assert (O/'report.html').read_text(encoding='utf8').count('data:image/png')==3
files=[f for f in O.iterdir() if f.suffix in ['.py','.html','.png','.csv','.txt'] and not f.name.startswith('20') and 'small' not in f.name and f.name!='draft.html']
dest=O/'XAUUSD_V77M.zip'
with zipfile.ZipFile(dest,'x',zipfile.ZIP_DEFLATED) as z:
 for f in files:z.write(f,f.name)
with zipfile.ZipFile(dest) as z:assert z.testzip() is None and all(z.read(f.name)==f.read_bytes() for f in files)
guard()
print(len(s),len(a),len(d),dest.stat().st_size)
