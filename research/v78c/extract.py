from pathlib import Path
import sys,hashlib
O=Path(__file__).resolve().parent;P=O.parent
sys.path[:0]=[str(P/'v77g'),str(P/'v77d12')]
from current_guard import guard
from replay import quotes
import pandas as pd,numpy as np
guard()
a=pd.read_csv(P/'v78b/audit.csv')
m=pd.read_csv(P/'R1_QA/train_2016_2025.csv')
assert len(m)==120 and a.year.between(2016,2025).all()
for i,r in enumerate(m.itertuples()):
 month=f'{2016+i//12}-{i%12+1:02}'
 rows=a[a.utc.str.startswith(month)]
 if rows.empty:continue
 if i%12==0:guard()
 t,b,h=quotes(month,r)
 for v in rows.itertuples():
  j=t.searchsorted(v.D);u=t.searchsorted(v.D+7200001)
  assert abs(b[j-1]*.001-v.bid)<1e-7 and abs(h[j-1]*.001-v.ask)<1e-7
  np.savez(O/f'{v.key}.npz',t=t[j:u]-v.D,b=b[j:u],h=h[j:u])
 del t,b,h
print('slices',len(list(O.glob('*.npz'))))
guard()
