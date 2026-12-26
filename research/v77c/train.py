from pathlib import Path
import sys,msvcrt,hashlib
import pandas as pd,numpy as np
from datetime import datetime,timezone
R=Path(__file__).resolve().parent
sys.path.insert(0,str(R.parent/'factor_deep3'))
from guard import guard
guard()
lock=open(R/'tick.lock','a+b');msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
def check():
 assert datetime.now(timezone.utc)<datetime(2026,12,19,21,30,tzinfo=timezone.utc)
check()
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from lightgbm import LGBMClassifier
def read(prefix):
 return pd.concat([pd.read_csv(R/f'{prefix}{y}-{m:02}.csv') for y in range(2016,2026) for m in range(1,13)],ignore_index=True)
d=pd.read_csv(R.parent/'v77/out.csv',low_memory=False)
assert d.year.between(2016,2025).all()
a=pd.concat([read('')]+[pd.read_csv(x) for x in R.glob('extra-*.csv')],ignore_index=True).join(d,on='uid',validate='1:1')
a=a[a.method=='V3']
b=read('confirm-')
assert not b.duplicated(['uid','h']).any() and b.groupby('uid').size().eq(3).all()
c=b.merge(a,on='uid',how='left',validate='m:1')
z=c[(c.h==0)&c.net60.notna()]
assert len(z)==len(a) and np.allclose(z.net60,z.result)
print('matched',len(z),'extra',c.year.isna().sum(),'missing',c.result.isna().sum())
assert c.year.notna().all()
c['hour']=pd.to_datetime(c.time,utc=True).dt.hour
cols='hour distance atr M5 M15 H1 H4 pos wait spread low high now reclaim retest cost stale'.split()+[k+str(h) for h in [5,30,120,300] for k in ['ticks','move','range']]
c=c.astype({k:float for k in cols+["decision","result","gap","h"]})
assert np.isfinite(c[cols]).all().all()
out=[]
for (side,h),g in c.groupby(['side','h'],sort=False):
 for y in range(2021,2026):
  check()
  tr=g[(g.year<y)&g.result.notna()&(g.gap<=120)&(g.stale<=5)]
  te=g[g.year==y].copy()
  assert tr.decision.max()+3601000<te.decision.min()
  for name,model in [('lr',make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=1000))),('gb',LGBMClassifier(n_estimators=60,num_leaves=7,min_child_samples=40,learning_rate=.04,n_jobs=1,verbosity=-1,random_state=77))]:
   model.fit(tr[cols],tr.result>0)
   te[name]=model.predict_proba(te[cols])[:,1]
   te[name+'BuySell']=(te[name]>=.55)&(te.stale<=5)
  out.append(te)
p=pd.concat(out).sort_values(['decision','uid','h'])
f=R/'candidate.csv'
p[['uid','decision','side','h','year','lr','gb','lrBuySell','gbBuySell','reclaim','retest','stale']].to_csv(f,index=False,mode='x')
print(hashlib.sha256(f.read_bytes()).hexdigest())
p.to_csv(R/'audit.csv',index=False,mode='x')
for k in ['lrBuySell','gbBuySell']:
 print(p[p[k]].groupby(['side','h']).result.agg(['size','mean']))
print(p.groupby(['side','h']).result.agg(['size','mean']))


