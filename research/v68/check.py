import numpy as np,pandas as pd,sys,joblib,warnings
from pathlib import Path
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R.parent/'factor_deep3'))
from guard import guard
guard();warnings.filterwarnings('ignore')
x=pd.read_csv(R.parent/'v67/features.csv',index_col='id',float_precision='round_trip')
d=pd.read_csv(R/'oof.csv',index_col='id');assert d.year.max()==2025
for year,g in d.groupby('year'):
 models=joblib.load(R/f'{year}.joblib');assert len(models)==18
 for k in ['net120','win','invalid','loss','norm','q10','q50','q90']:
  vals=[]
  for name in ([k] if k.startswith('q') else [n+'_'+k for n in ['LR','LGB','XGB']]):
   m=models[name];u=x.loc[g.index];vals.append(m.predict_proba(u)[:,1] if hasattr(m,'predict_proba') else m.predict(u))
  assert np.allclose(np.mean(vals,0),g[k if k.startswith('q') else 'p'+k],atol=.0001)
p=pd.read_csv(R/'pred.csv');t=pd.read_csv(R/'trades.csv');assert not t.duplicated(['strategy','date']).any()
for k in ['first','positive','r50','r75','r25','main','relative']:
 assert list(p[p[k]].drop_duplicates('date').id)==list(t[t.strategy==k].id)
a=t[t.strategy=='first'].set_index('date');b=t[t.strategy=='r50'].set_index('date')
print(a.loss.mean(),b.loss.mean(),a.loc[b.index].net120.mean(),b.net120.mean(),(~a.index.isin(b.index)).sum(),a.loc[~a.index.isin(b.index)].net120.mean())
print((a.loc[b.index].id!=b.id).sum())
rng=np.random.default_rng(68);u=np.zeros(20000)
for yr,g in a.groupby('year'):
 n=sum(b.year==yr);ind=np.argpartition(rng.random((20000,len(g))),n,axis=1)[:,:n];u+=g.net120.values[ind].sum(1)
print('random',np.mean(u/len(b)),np.quantile(u/len(b),[.025,.975]))
guard()
