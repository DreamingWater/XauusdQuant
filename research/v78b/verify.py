from pathlib import Path
import pandas as pd,numpy as np,json,sys
from PIL import Image
O=Path(__file__).resolve().parent
sys.path.insert(0,str(O.parent/'v77g'))
from current_guard import guard
guard()
a=pd.read_csv(O/'audit.csv');z=pd.read_csv(O/'levels.csv');bars=json.loads((O/'bars.json').read_text())
assert len(a)==468 and len(z)==5271
short=0
for r in a.itertuples():
 t=z[z.key==r.key]
 for tf,v in bars[str(r.key)].items():
  assert 0<len(v)<=72
  short+=len(v)<72
  assert (t[t.tf==tf]['asof']==getattr(r,tf+'_ms')).all()
  assert all(l<=min(o,c)<=max(o,c)<=h for o,h,l,c in v)
 for name,u in [('AB',t[t.peak|(t.pivots>0)]),('all',t),('A',t[t.pivots>=np.where(t.peak,1,2)]),('peak',t[t.peak]),('P2',t[t.peak|(t.pivots>=2)])]:
  e=r.ask if r.side==1 else r.bid
  hit=((u.lo<=e)&(u.hi>=e)).any()
  assert hit==getattr(r,name+'_hit')
  price=u.lo[u.lo>e].min() if r.side==1 else u.hi[u.hi<e].max()
  cost=(r.ask+r.bid)*.00015
  for k,stop in [('base',r.extreme),('wide',r.wide),('deep',r.deep)]:
   val=np.nan if hit else (abs(price-e)-cost)/(abs(e-stop)+cost)
   assert np.isclose(val,getattr(r,name+'_'+k),equal_nan=True)
 assert r.side*(r.wide-r.invalid_ref)<=1e-8
 assert r.pass2==(r.room>=r.dist_for_2)
c=a.mid*.0005+a.spread
a['joint']=(a.room-c)/(a.side*(a.entry_ref-a.deep)+c)
a['C_first']=False
for i,r in a[a.pass2].iterrows():
 t=z[(z.key==r.key)&(z.grade=='C')]
 a.loc[i,'C_first']=(t.overlap|((t.distance>0)&(t.distance<r.room))).any()
print('short',short,'joint',a.loc[a.joint>=2,['key','joint','C_first']],'C',a.C_first.sum())
print('first',a.iloc[0].key,[(k,len(v)) for k,v in bars[str(a.iloc[0].key)].items()])
print('median risk change', (a.risk_wide-a.risk).median())
a[a.pass2].to_csv(O/'focus.csv',index=False,encoding='utf-8-sig')
print(a[a.key.isin([9521,10883,54921,82231])][['key','wide','deep','AB_wide','joint','C_first']])
guard()
