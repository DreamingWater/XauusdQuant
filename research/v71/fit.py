import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
import warnings;warnings.filterwarnings('ignore')
from pathlib import Path
import pandas as pd,numpy as np
from sklearn.linear_model import LogisticRegression,Ridge
from sklearn.preprocessing import StandardScaler
from lightgbm import LGBMClassifier as LC,LGBMRegressor as LR
from xgboost import XGBClassifier as XC,XGBRegressor as XR
from catboost import CatBoostClassifier as CC,CatBoostRegressor as CR
R=Path(__file__).resolve().parent
X=pd.read_parquet(R/'x.parquet');u=np.load(R/'grid.npz');d=pd.read_csv(R.parent/'v70/results.csv',parse_dates=['time'])
y=u['y'];i=X.id.values;j=X.minute.values//5
z=X[['id','minute','now']].copy();z['year']=d.year.values[i];z['exit']=y[i,j];z['base']=y[i,-1];z['value']=z.base-z.exit
z['fail']=(z.value<=-20).astype(int);z['win']=(z.base>0).astype(int)
X=X.drop(columns='id').values
out=[]
for yr in range(2021,2026):
 tr=u['ok'][i]&(d.time.values[i]+np.timedelta64(120,'m')+np.timedelta64(62,'s')<np.datetime64(str(yr)+'-01-01'))
 te=u['ok'][i]&(z.year.values==yr)
 sc=StandardScaler();a=sc.fit_transform(X[tr]);b=sc.transform(X[te]);t=z[te].copy()
 assert not set(i[tr])&set(i[te])
 L=dict(n_estimators=65,num_leaves=10,min_child_samples=180,learning_rate=.055,n_jobs=3,verbosity=-1,random_state=71)
 H=dict(n_estimators=65,max_depth=3,learning_rate=.055,n_jobs=3,tree_method='hist',random_state=71)
 C=dict(iterations=65,depth=4,learning_rate=.055,thread_count=3,verbose=False,allow_writing_files=False,random_seed=71)
 for k in ['value','fail','win']:
  v=z[k].values[tr];reg=k=='value'
  t[k+'Hist']=t.minute.map(z[tr].groupby('minute')[k].mean())
  for name,model in zip(['Linear','Light','XGB','Cat'],[Ridge(500),LR(**L),XR(**H),CR(**C)] if reg else [LogisticRegression(C=.1,max_iter=250),LC(**L),XC(**H),CC(**C)]):
   model.fit(a,v);t[k+name]=model.predict(b) if reg else model.predict_proba(b)[:,1]
  t[k+'Avg']=t[[k+n for n in ['Linear','Light','XGB','Cat']]].mean(axis=1)
  cols=[0,1];aa=z[['minute','now']].values
  t[k+'Simple']=LR(**L).fit(aa[tr],v).predict(aa[te]) if reg else LC(**L).fit(aa[tr],v).predict_proba(aa[te])[:,1]
 for level in [.1,.5,.9]:
  t['q'+str(int(level*100))]=LR(**L,objective='quantile',alpha=level).fit(a,z.value.values[tr]).predict(b)
 for h in [3,6,12]:
  mask=tr&(j+h<=24);test=te&(j+h<=24)
  v=y[i[mask],j[mask]+h]-y[i[mask],j[mask]]
  t.loc[test[te],'p'+str(h*5)]=LC(**L).fit(X[mask],v>0).predict_proba(X[test])[:,1]
  t.loc[test[te],'r'+str(h*5)]=y[i[test],j[test]+h]-y[i[test],j[test]]
 out.append(t);print(yr,len(t))
pd.concat(out).sort_values(['id','minute']).to_parquet(R/'pred.parquet')
