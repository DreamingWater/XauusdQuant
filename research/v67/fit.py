import os,sys
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
import pandas as pd,numpy as np,joblib, warnings
from sklearn.linear_model import LogisticRegression,Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from lightgbm import LGBMClassifier,LGBMRegressor
from xgboost import XGBClassifier,XGBRegressor
R=Path(__file__).resolve().parent;P=R.parent;sys.path.insert(0,str(P/'factor_deep3'))
from guard import guard
guard()
r=pd.read_csv(P/'v66/results.csv',parse_dates=['time','order'])
a=r[r['mode']=='I'].set_index('id').sort_values('time');c=r[r['mode']=='C'].set_index('id').loc[a.index]
assert a.time.is_monotonic_increasing and a.year.max()==2025 and len(a)==2226 and (a.time==c.time).all()
x=a['width trend efficiency body position trigger prior spread range slot'.split()].copy()
for k in [1,5,7]:x['E'+str(k)]=(a.E==k).astype(float)
b=pd.read_parquet(P/'bars_checked/train_2016_2025/M15.parquet').set_index('available_utc')
close=(b.bid_close+b.ask_close)/2
for k in [4,12,32]:
 assert ((a.time.values-b.index.values[b.index.get_indexer(a.time)-k])==np.timedelta64(15*k,'m')).all()
 x['ret'+str(k)]=close.pct_change(k).reindex(a.time).values*10000*a.side
 x['vol'+str(k)]=close.pct_change().rolling(k).std().reindex(a.time).values*10000
 x['eff'+str(k)]=(close.diff(k).abs()/close.diff().abs().rolling(k).sum()).reindex(a.time).values
assert np.isfinite(x).all().all()
o=pd.read_parquet(P/'v65/outcomes.parquet').query('h==120').set_index('id').loc[a.index]
assert np.allclose(o.net,a.net120)
d=a[['time','E','year','net120','delay','net30','net60','net240']].copy()
d['waitNet']=c.net120.fillna(0);d['waitTime']=c.order
for h in [5,15,30]:d['c'+str(h)]=(c.order<=a.time+pd.Timedelta(minutes=h)).astype(int)
d['invalid']=(c.status=='invalid').astype(int);d['win']=(a.net120>0).astype(int)
d['tp']=(o['first']=='TP').astype(float).where(o.mfe.notna())
d['mfe']=o.mfe;d['risk']=-o.mae
x.to_csv(R/'features.csv');d.to_csv(R/'labels.csv')
warnings.filterwarnings('ignore',message='X does not have valid feature names.*')
for year in range(2021,2026):
 tr=a.time<pd.Timestamp(str(year),tz='UTC')-pd.Timedelta(days=7);te=a.year==year;models={}
 for name in ['LR','LGB','XGB']:
  for target in ['c5','c15','c30','invalid','win','tp','mfe','risk','net120']:
   clf=target not in ['mfe','risk','net120'];y=d[target];m=tr&y.notna()
   if name=='LR':model=make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=500) if clf else Ridge(alpha=100))
   elif name=='LGB':model=(LGBMClassifier if clf else LGBMRegressor)(n_estimators=60,max_depth=3,num_leaves=7,min_child_samples=45,learning_rate=.045,reg_lambda=5,n_jobs=1,random_state=67,verbosity=-1)
   else:model=(XGBClassifier if clf else XGBRegressor)(n_estimators=60,max_depth=3,min_child_weight=15,learning_rate=.045,reg_lambda=5,n_jobs=1,random_state=67,tree_method='hist')
   model.fit(x[m],y[m]);key=name+'_'+target;models[key]=model
   d.loc[te,key]=model.predict_proba(x[te])[:,1] if clf else model.predict(x[te])
 joblib.dump(models,R/f'{year}.joblib',compress=3)
 print(year,tr.sum(),te.sum());guard()
d[d.year>=2021].to_csv(R/'pred.csv')
