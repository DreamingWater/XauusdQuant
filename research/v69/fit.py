import os,sys,warnings,joblib
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
import pandas as pd,numpy as np
from sklearn.linear_model import LogisticRegression,Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from lightgbm import LGBMClassifier,LGBMRegressor
from xgboost import XGBClassifier,XGBRegressor
R=Path(__file__).resolve().parent;P=R.parent;sys.path.insert(0,str(P/'v65'))
from events import inputs,guard
guard();warnings.filterwarnings('ignore')
v=inputs();d=v[v.event>0].reset_index(drop=True);d['year']=d.time.dt.year
old=pd.read_csv(P/'v68_all/eight.csv',parse_dates=['time'])
assert len(d)==12395 and d.year.max()==2025 and d.time.equals(old.time) and d.event.equals(old.event) and d.time.is_unique
g=pd.read_parquet(P/'r7_run/grid.parquet');assert g.index.max().year==2025
u=d.time+pd.Timedelta(seconds=1);a=g.reindex(u).reset_index(drop=True)
for h in [30,60,120,240]:
 b=g.reindex(u+pd.Timedelta(minutes=h)).reset_index(drop=True)
 d['n'+str(h)]=np.where(d.side>0,b.bid-a.ask,a.bid-b.ask)*20000/(a.ask+a.bid)-3
 assert np.allclose(d['n'+str(h)],old['n'+str(h)],equal_nan=True)
d['loss']=(d.n120<=-20).astype(float).where(d.n120.notna());d['win']=(d.n120>0).astype(float).where(d.n120.notna())
d['segment']=((d.time.diff()>pd.Timedelta(minutes=30))|d.date.ne(d.date.shift())).cumsum()
d['seq']=d.groupby('date').cumcount()+1;d['rep']=d.groupby(['date','event']).cumcount()+1
d['period']=pd.cut(d.time.dt.hour,[0,8,11,15],labels=['06-08','09-11','12-15'])
s=d.side;w=d.hi-d.lo
m=pd.read_parquet(P/'bars_checked/train_2016_2025/M15.parquet').set_index('available_utc')
c=(m.bid_close+m.ask_close)/2
x=pd.DataFrame(dict(width=d.width,trend=s*d.score,eff=d.eff,body=s*(d.close-d.open)/w,position=s*(d.position-.5),trigger=s*(d.close-d.prev)/w,prior=s*(d.prev-d.start)/w,spread=((m.ask_close-m.bid_close)*1e4/c).reindex(d.time).values,range=(d.high-d.low)/w,slot=d.slot,seq=d.seq,repeat=d.rep))
for i in range(1,9):x['E'+str(i)]=(d.event==i).astype(float)
for i in [4,12,32]:
 x['move'+str(i)]=c.pct_change(i).reindex(d.time).values*1e4*s
 x['vol'+str(i)]=c.pct_change().rolling(i).std().reindex(d.time).values*1e4
assert np.isfinite(x).all().all()
x.to_csv(R/'features.csv',index_label='id')
for year in range(2019,2026):
 cut=pd.Timestamp(str(year),tz='UTC')-pd.Timedelta(days=7);tr=(d.time<cut)&d.n120.notna();te=d.year==year;models={}
 for target in ['loss','win','n120']:
  clf=target!='n120';pp=[]
  for tag in ['linear','light','xgb']:
   if tag=='linear':model=make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=500) if clf else Ridge(alpha=100))
   elif tag=='light':model=(LGBMClassifier if clf else LGBMRegressor)(n_estimators=60,max_depth=3,num_leaves=7,min_child_samples=45,learning_rate=.045,reg_lambda=5,n_jobs=1,random_state=69,verbosity=-1)
   else:model=(XGBClassifier if clf else XGBRegressor)(n_estimators=60,max_depth=3,min_child_weight=15,learning_rate=.045,reg_lambda=5,n_jobs=1,random_state=69,tree_method='hist')
   model.fit(x[tr],d.loc[tr,target]);models[tag+target]=model
   p=model.predict_proba(x[te])[:,1] if clf else model.predict(x[te]);d.loc[te,tag+target]=p;pp.append(p)
  d.loc[te,'p'+target]=np.mean(pp,0)
 if year>=2021:d.loc[te,'cut']=d.loc[d.time<cut,'ploss'].median()
 joblib.dump(models,R/f'{year}.joblib',compress=3);print(year,tr.sum(),te.sum());guard()
d['R50']=d.ploss<=d.cut;d['Q']=d.R50&(d.pwin>=.45)&(d.pn120>0)
d.to_csv(R/'signals.csv',index_label='id')
pd.Series(sorted(v.date.unique()),name='date').to_csv(R/'dates.csv',index=False)
