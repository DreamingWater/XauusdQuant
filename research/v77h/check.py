from pathlib import Path
import sys,pandas as pd,numpy as np,zipfile
O=Path(__file__).resolve().parent
sys.path.insert(0,str(O.parent/'v77g'))
from current_guard import guard
guard()
a=pd.read_csv(O/'accounts.csv');s=pd.read_csv(O/'summary.csv')
assert len(s)==42 and a.oz.eq(1).all() and a.year.between(2016,2025).all()
for r in s.itertuples():
 g=a[(a.tag==r.tag)&(a.sc==r.sc)]
 bal=peak=1e5;dd=last=0
 for x in g.itertuples():
  assert last<x.decision<x.entry<x.exit
  last=x.exit
  dd=max(dd,x.localDD,peak-bal-x.low)
  peak=max(peak,bal+x.high)
  bal+=x.side*(x.exitPrice-x.entryPrice)-x.fee
  assert abs(bal-x.nav)<1e-6
 assert abs(dd-r.dd)<1e-6 and abs(bal-1e5-r.net)<1e-6
assert np.allclose(s.gross-s.spread-s.fee,s.net)
assert (O/'report.html').read_text(encoding='utf8').count('data:image/png')==2
files=[O/f for f in 'report.html cases.png equity.png accounts.csv annual.csv summary.csv features.csv scores.csv examples.csv auc.csv features.py report.py check.py README.md'.split()]
target=O/'XAUUSD_V77H.zip'
with zipfile.ZipFile(target,'x',zipfile.ZIP_DEFLATED) as z:
 for f in files:z.write(f,f.name)
with zipfile.ZipFile(target) as z:assert z.testzip() is None and all(z.read(f.name)==f.read_bytes() for f in files)
guard()
print(len(a),len(s),target.stat().st_size)
