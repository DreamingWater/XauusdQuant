from pathlib import Path
import pandas as pd,numpy as np
from lightgbm import LGBMClassifier
from sklearn.metrics import roc_auc_score
R=Path(__file__).resolve().parent;P=R.parent
d=pd.read_csv(P/'v72/all.csv',parse_dates=['time'])
z=pd.read_csv(P/'v72/pred.csv');z=z[(z.delay==0)&(z.end==120)]
h=pd.read_csv(P/'v73/oos.csv');h=h[(h.delay==0)&(h.band=='D5')]
d=d.merge(z[['id','alert']],how='left').merge(h[['id','origExit']],how='left')
d.to_csv(R/'signals.csv',index=False)
x=pd.read_parquet(P/'v72/features.parquet');x=x[x.delay==0].dropna(axis=1,how='all').set_index('id')
e=pd.read_csv(R/'events.csv').merge(d[['id','time','year','event','side','status','alert','focus','date','segment','base','Avg','origExit']])
out=[];metrics=[]
for band,t in e.groupby('band'):
 X=np.c_[x.loc[t.id].values,t[['D','minute','direction','squeeze','ticks','overshoot','adverse','width','impulse']].values]
 for yr in range(2021,2026):
  tr=(t.time+pd.Timedelta(seconds=7262)<pd.Timestamp(str(yr),tz='UTC')).values
  te=(t.year==yr).values
  assert not set(t.id[tr])&set(t.id[te])
  b=t[te].copy()
  for target in ['sweep','extend']:
   model=LGBMClassifier(n_estimators=50,num_leaves=7,min_child_samples=75,learning_rate=.05,n_jobs=3,verbosity=-1,random_state=74)
   model.fit(X[tr],t[target].values[tr]);b[target+'P']=model.predict_proba(X[te])[:,1]
  out.append(b)
v=pd.concat(out).sort_values(['id','band']);assert v.alert.notna().all()
v['high']=v.alert>=.6;v['safe']=v.sweepP<.20
v['compress']=(v['squeeze']<=.25)&v.hold
v['joint']=v.safe&v.accel&(v.extendP>=.5)
v.to_csv(R/'oos.csv',index=False)
for (k,yr),t in pd.concat([v,v.assign(year=0)]).groupby(['band','year']):
 metrics.append([k,yr,len(t),t.sweep.mean(),t.back.mean(),t.extend.mean(),roc_auc_score(t.sweep,t.sweepP),roc_auc_score(t.extend,t.extendP),t.sweep[t.safe].mean(),t.sweep[~t.safe].mean(),t.net[t.safe].mean(),t.net[~t.safe].mean()])
f=pd.DataFrame(metrics,columns='band year n sweep back extend sweepAUC extendAUC lowRate highRate lowNet highNet'.split())
f.to_csv(R/'risk.csv',index=False);print(f[f.year==0].round(3).to_string(index=False));print(v.isna().sum()[lambda x:x>0])
