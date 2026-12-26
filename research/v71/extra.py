from pathlib import Path
import pandas as pd,numpy as np
from lightgbm import LGBMRegressor,LGBMClassifier
R=Path(__file__).resolve().parent
x=pd.read_parquet(R/'x.parquet');a=pd.read_parquet(R/'tick.parquet');u=np.load(R/'grid.npz');d=pd.read_csv(R.parent/'v70/results.csv',parse_dates=['time'])
z=pd.read_parquet(R/'pred.parquet')
i=x.id.values;j=x.minute.values//5
y=u['y'];v=y[i,-1]-y[i,j]
X=np.c_[x.drop(columns='id').values,a.values]
print('missing',a.isna().any(axis=1).sum())
for yr in range(2021,2026):
 tr=u['ok'][i]&(d.time.values[i]+np.timedelta64(7262,'s')<np.datetime64(str(yr)+'-01-01'))
 te=z.year.eq(yr);idx=z.index[te]
 for name,target in [('value',v),('win',y[i,-1]>0),('fail',v<=-20)]:
  model=(LGBMRegressor if name=='value' else LGBMClassifier)(n_estimators=65,num_leaves=10,min_child_samples=180,learning_rate=.055,n_jobs=3,verbosity=-1,random_state=71).fit(X[tr],target[tr])
  z.loc[te,name+'Tick']=model.predict(X[idx]) if name=='value' else model.predict_proba(X[idx])[:,1]
z.to_csv(R/'nodes.csv',index=False)
