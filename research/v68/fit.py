import sys,os,warnings,joblib
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.linear_model import LogisticRegression,Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from lightgbm import LGBMClassifier,LGBMRegressor
from xgboost import XGBClassifier,XGBRegressor
R=Path(__file__).resolve().parent;P=R.parent;sys.path.insert(0,str(P/'factor_deep3'))
from guard import guard
guard();warnings.filterwarnings('ignore')
def read(k):return pd.read_csv(P/'v67'/f'{k}.csv',index_col='id',float_precision='round_trip')
x=read('features');d=read('labels');old=read('pred');d.time=pd.to_datetime(d.time)
assert x.index.equals(d.index) and d.year.max()==2025
d['loss']=(d.net120<=-20).astype(int);d['scale']=x.vol32.clip(lower=1)*np.sqrt(8)
d['norm']=d.net120/d.scale
for year in range(2018,2026):
 tr=d.time<pd.Timestamp(str(year),tz='UTC')-pd.Timedelta(days=7);te=d.year==year;models={}
 for target in ['net120','invalid','win','loss','norm']:
  clf=target in ['invalid','win','loss'];y=d[target];pr=[]
  for name in ['LR','LGB','XGB']:
   if name=='LR':model=make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=500) if clf else Ridge(alpha=100))
   elif name=='LGB':model=(LGBMClassifier if clf else LGBMRegressor)(n_estimators=60,max_depth=3,num_leaves=7,min_child_samples=45,learning_rate=.045,reg_lambda=5,n_jobs=1,random_state=67,verbosity=-1)
   else:model=(XGBClassifier if clf else XGBRegressor)(n_estimators=60,max_depth=3,min_child_weight=15,learning_rate=.045,reg_lambda=5,n_jobs=1,random_state=67,tree_method='hist')
   model.fit(x[tr],y[tr]);key=name+'_'+target;models[key]=model
   a=model.predict_proba(x[te])[:,1] if clf else model.predict(x[te])
   if year>=2021 and key in old:assert np.allclose(a,old.loc[x.index[te],key],atol=.0001)
   pr.append(a)
  d.loc[te,'p'+target]=np.mean(pr,0)
 for alpha in [.1,.5,.9]:
  k='q'+str(int(alpha*100));m=LGBMRegressor(objective='quantile',alpha=alpha,n_estimators=60,num_leaves=7,min_child_samples=45,learning_rate=.045,verbosity=-1,n_jobs=1,random_state=68).fit(x[tr],d.net120[tr]);models[k]=m;d.loc[te,k]=m.predict(x[te])
 joblib.dump(models,R/f'{year}.joblib',compress=3);print(year,tr.sum(),te.sum());guard()
d['scaled']=d.pnorm*d.scale
d[d.year>=2018].to_csv(R/'oof.csv')
