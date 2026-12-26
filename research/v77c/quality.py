from pathlib import Path
import sys,hashlib,pandas as pd,numpy as np
from sklearn.metrics import roc_auc_score,brier_score_loss
R=Path(__file__).resolve().parent
sys.path.insert(0,str(R.parent/'factor_deep3'))
from guard import guard
guard()
assert pd.Timestamp.now(tz='UTC')<pd.Timestamp('2026-12-19 21:30Z')
c=R/'candidate.csv'
assert hashlib.sha256(c.read_bytes()).hexdigest()=='0e4102a45e7c5776e6d94028fff3344568b7d95655b9fb2cf6b00f345620141b'
d=pd.read_csv(R/'audit.csv')
k=pd.read_csv(c)
pd.testing.assert_frame_equal(k,d[k.columns])
assert d.year.between(2021,2025).all() and d.uid.nunique()==1582
s=pd.read_csv(R/'exitStats.csv')
assert len(s)==162 and s.lo.max()<0
out=[]
for (h,side),g in d.groupby(['h','side']):
 for y,z in [(0,g),*g.groupby('year')]:
  for name in ['gb','lr']:
   p=z[name];win=z.result.gt(0)
   chosen=z[name+'BuySell']
   assert (chosen==((p>=.55)&z.stale.le(5))).all()
   ret=z.result[chosen]
   out.append([h,side,y,name,len(p),roc_auc_score(win,p),brier_score_loss(win,p),p.mean(),win.mean(),sum(chosen),p[chosen].mean(),win[chosen].mean(),ret.mean(),z.result[~chosen].mean(),ret[ret>0].mean(),ret[ret<=0].mean()])
t=pd.DataFrame(out,columns='h side year model n auc brier p win selected selectedP selectedWin net skippedNet gain loss'.split())
t.to_csv(R/'quality.csv',index=False,mode='x')
print(t.query('year==0 and h==60').round(3).to_string(index=False))
print(s.nlargest(3,'avg')[['model','h','side','rule','avg','n','lo','hi','positiveYears']])
