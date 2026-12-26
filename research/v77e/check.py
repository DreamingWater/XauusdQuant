import pandas as pd,numpy as np,zipfile,hashlib,sys
from pathlib import Path
O=Path(__file__).resolve().parent;P=O.parent
sys.path.insert(0,str(P/'factor_deep3'))
from guard import guard
guard()
s=pd.read_csv(O/'summary.csv');a=pd.read_csv(O/'accounts.csv')
u=pd.read_csv(O/'universe.csv')
assert len(s)==60 and len(u)==16404
assert (u.groupby('uid').size()==6).all()
assert np.allclose(u.net+u.fee,u.trade*u.oz*(u.exitPrice-u.entryPrice))
assert (u.entry>u.decision+u.sc.map({'main':1000,'stress':3000,'spread':1000})).all()
assert (u.decision==u.touch+900000).all()
for r in s.itertuples():
 x=a[(a.sc==r.sc)&(a.kind==r.kind)&(a.group==r.group)]
 assert len(x)==r.n
 if not len(x):continue
 assert (x.decision.values[1:]>x.exit.values[:-1]).all()
 if r.group in ['model','joint','covered']:assert x.year.min()>=2024
 high=bal=1e5;dd=0
 for t in x.itertuples():
  dd=max(dd,high-(bal+t.low),t.localDD);high=max(high,bal+t.high)
  bal+=t.trade*t.oz*(t.exitPrice-t.entryPrice)-t.fee
  assert abs(bal-t.nav)<1e-6
 assert abs(dd-r.dd)<1e-6 and abs(bal-r.end)<1e-6
 assert abs(r.gross-r.spread-r.fee-r.net)<1e-6
html=(O/'draft.html').read_text(encoding='utf8').replace('__FIND__',(O/'findings.txt').read_text(encoding='utf-8-sig'))
assert html.count('data:image/png')==2 and '__FIND__' not in html
(O/'report.html').write_text(html,encoding='utf8')
files=[O/n for n in 'report.html equity.png cases.png accounts.csv universe.csv annual.csv pairs.csv summary.csv run.py stats.py report.py check.py findings.txt README.md'.split()]
dst=O/'XAUUSD_V77E.zip'
with zipfile.ZipFile(dst,'x',zipfile.ZIP_DEFLATED) as z:
 for f in files:z.write(f,f.name)
 for f in ['engine.py','replay.py']:z.write(P/'v77d12'/f,'v77d12/'+f)
with zipfile.ZipFile(dst) as z:
 assert z.testzip() is None and all(z.read(f.name)==f.read_bytes() for f in files)
print('OK',len(a),len(u),dst.stat().st_size,hashlib.sha256(dst.read_bytes()).hexdigest())
