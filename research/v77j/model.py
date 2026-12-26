from pathlib import Path
import sys,pandas as pd,numpy as np
O=Path(__file__).resolve().parent;P=O.parent
sys.path.insert(0,str(P/'v77g'))
from current_guard import guard
guard()
from sklearn.linear_model import Ridge,LogisticRegression
from sklearn.ensemble import ExtraTreesRegressor,ExtraTreesClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
files=sorted(O.glob('20??-??.csv'));assert len(files)==120
t=pd.concat([v for p in files if len(v:=pd.read_csv(p))],ignore_index=True)
keys=['uid','h','delay']
d=pd.read_csv(P/'v77i/paths.csv').merge(t,on=keys,validate='1:1')
assert len(d)==16404 and d.year.between(2016,2025).all()
assert np.allclose(d.timed,d.pnl) and np.allclose(d.mfe,d.high.clip(lower=0)) and np.allclose(d.mae,(-d.low).clip(lower=0))
assert (d.entry==d.enter).all() and (d.end<=d.leave).all() and (d.end>=d.entry).all()
assert np.allclose(d.loc[d.barrier==0,'bracket'],d.loc[d.barrier==0,'timed'])
assert ((d.barrier!=1)|(d.mfe>=d.atr)).all() and ((d.barrier!=-1)|(d.mae>=.5*d.atr)).all()
d=d.merge(pd.read_csv(P/'v77h/features.csv')[['uid','periods','last','eff','body','pull','approach','recover','force']],on='uid',validate='m:1')
d['distance']=(d.mid-d.level)*d.side/d.atr
d['hour']=pd.to_datetime(d.decision,unit='ms').dt.hour
d['weekday']=pd.to_datetime(d.decision,unit='ms').dt.weekday
d['vol']=1e4*d.atr/d.mid;d['friction']=(d.spread+.0003*d.mid)/d.atr
features='side periods hour weekday vol friction distance move last eff body pull approach recover force'.split()
assert d.loc[d.ready,features].notna().all().all()
d=d.sort_values(['decision','uid'])
d[keys+'year side decision entry end leave openPx direct barrier trigger bracket timed mfe mae atr bFav bBad'.split()].to_csv(O/'labels.csv',index=False)
d=d[d.ready]
regs=['fav','bad','fixed','stop']
cats=['direct','barrier','win','winB']
folds=[];pred=[];scores=[]
for h,g in d[d.delay==1000].groupby('h'):
 g=g.copy()
 g['fixed']=g.timed/g.atr;g['stop']=g.bracket/g.atr
 g['win']=(g.timed>0).astype(int);g['winB']=(g.bracket>0).astype(int)
 for year in range(2020,2026):
  cutoff=pd.Timestamp(str(year),tz='UTC').value//1000000
  train=g[(g.year<year)&(g.leave<cutoff)];z=g[g.year==year].copy()
  assert train.leave.max()<cutoff<=z.decision.min()
  folds.append([h,year,len(train),len(z),train.leave.max(),z.decision.min()])
  scale=StandardScaler()
  X=scale.fit_transform(train[features].astype(float));Z=scale.transform(z[features].astype(float))
  for name in ['prior','linear','trees']:
   if name=='prior':v=np.tile(train[regs].mean().values,(len(z),1))
   else:
    model=Ridge(alpha=100) if name=='linear' else ExtraTreesRegressor(n_estimators=48,max_depth=5,min_samples_leaf=40,random_state=77,n_jobs=1)
    v=model.fit(X,train[regs]).predict(Z)
   for j,k in enumerate(regs):z[name+k]=v[:,j]
   for k in cats:
    classes=np.array([-1,0,1] if k in cats[:2] else [0,1])
    if name=='prior':pr=np.tile([(train[k]==c).mean() for c in classes],(len(z),1))
    else:
     model=LogisticRegression(C=.05,max_iter=500) if name=='linear' else ExtraTreesClassifier(n_estimators=48,max_depth=5,min_samples_leaf=40,random_state=77,n_jobs=1)
     model.fit(X,train[k]);pr=np.zeros((len(z),len(classes)))
     pr[:,np.searchsorted(classes,model.classes_)]=model.predict_proba(Z)
    for j,c in enumerate(classes):z[name+k+str(c)]=pr[:,j]
  pred.append(z)
pd.DataFrame(folds,columns='h year train test lastTrain firstTest'.split()).to_csv(O/'folds.csv',index=False)
x=pd.concat(pred)
x.to_csv(O/'predictions.csv',index=False)
for h,g in x.groupby('h'):
 for y,z in [(0,g),*g.groupby('year')]:
  for name in ['prior','linear','trees']:
   for k in cats:
    classes=[-1,0,1] if k in cats[:2] else [0,1]
    probs=z[[name+k+str(c) for c in classes]].values
    truth=z[k].values
    loss=np.mean(((probs-(truth[:,None]==classes))**2).sum(1))
    hit=truth!=0 if k in cats[:2] else np.ones(len(z),bool)
    score=probs[:,-1]/np.maximum(1e-9,probs[:,0]+probs[:,-1])
    auc=roc_auc_score(truth[hit]==1,score[hit])
    scores.append([h,y,name,k,len(z),hit.sum(),loss,auc,(np.array(classes)[probs.argmax(1)]==truth).mean()])
   for k in regs:
    a=z[k];p=z[name+k]
    scores.append([h,y,name,k,len(z),len(z),np.mean((a-p)**2),a.rank().corr(p.rank()) if p.nunique()>1 else np.nan,np.mean(abs(a-p))])
s=pd.DataFrame(scores,columns='h year model target n hits loss rank aux'.split())
s.to_csv(O/'metrics.csv',index=False)
print(s.query('year==0 and h==60').round(4).to_string(index=False))
guard()
