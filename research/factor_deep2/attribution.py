from guard import *
import numpy as np,pandas as pd
guard()
d=pd.read_parquet(ROOT/'micro_study/opportunities.parquet')
p=pd.read_parquet(R/'predictions.parquet')
p=p[p.index.year>=p.fold]
scores=p.pivot(columns='model',values='h2')
assert scores.index.year.min()==2020 and scores.index.year.max()==2025
q=d.loc[scores.index]
truth=(q.b7200+q.a7200-q.b0-q.a0)
base=ROOT/'factor_transformer'
prev=pd.read_csv(base/'summary.csv').set_index('model')
summary=pd.read_csv(R/'summary.csv').set_index('model')
for k in ['Tbase','Tplus']:
    for c in ['n','net','long','win','gross','total','lo','hi','gain','missing','double']:
        assert np.isclose(summary.loc[k,c],prev.loc[k,c]),(k,c)
v=pd.read_csv(R/'trades.csv',parse_dates=['time']).set_index('time')
models=list(scores.columns)
cash=[];dec=[];attr=[]
def trade(raw,u):
    return pd.Series(np.where(u>0,raw.b7200-raw.a0,raw.b0-raw.a7200),index=raw.index)*20000/(raw.b0+raw.a0)-3
for k in models:
    times=v[v.model==k]
    assert len(times)==times.index.normalize().nunique()
    z=p[p.model==k]
    for year in range(2020,2026):
        assert len(z[z.index.year==year])>0
    first=z[z.h2.abs()>z.threshold].groupby(lambda x:x.date()).head(1)
    assert first.index.equals(times.index)
    a=q.loc[times.index]
    net=trade(a,scores.loc[times.index,k])
    assert np.allclose(net,times.net,equal_nan=True)
    for s in models+['Long']:
        side=scores.loc[times.index,s] if s!='Long' else pd.Series(1,index=times.index)
        alt=trade(a,side)
        valid=truth.loc[times.index].notna()
        attr.append(dict(clock=k,side=s,n=alt.count(),net=alt.mean(),acc=100*((truth.loc[times.index]*side)[valid]>0).mean()))
    for fold,part in z.groupby('fold'):
        conf=part.h2.abs()/part.threshold
        for bucket,sub in part.groupby(pd.cut(conf,[0,.5,1,1.5,np.inf],include_lowest=True),observed=True):
            pnl=trade(q.loc[sub.index],sub.h2)
            active=pnl.notna()
            dec.append(dict(model=k,fold=fold,band=str(bucket),n=active.sum(),hits=((truth.loc[sub.index]*sub.h2)[active]>0).sum(),net=pnl.sum()))
    for yr,block in times.groupby(times.index.year):
        cash.append(dict(model=k,year=yr,trades=block.net.count(),sum_bp=block.net.sum(),long_bp=block.long.sum()))
pd.DataFrame(cash).to_csv(R/'yearly_sum.csv',index=False)
pd.DataFrame(attr).to_csv(R/'swap.csv',index=False)
bands=pd.DataFrame(dec).groupby(['model','band'])[['n','hits','net']].sum()
bands['acc']=100*bands.hits/bands.n;bands['mean']=bands.net/bands.n
bands.to_csv(R/'confidence.csv')
loss=pd.read_csv(R/'loss.csv')
assert len(loss)==252 and np.isfinite(loss.loss).all()
assert len(loss.query("stage=='mask'"))==36
stats=pd.read_csv(R/'direction_year.csv').pivot(index='year',columns='model',values='acc')
wins=(stats.MSssl>stats[['Tplus','Long']].max(axis=1)).sum()
crit=pd.read_csv(R/'contrast.csv').iloc[:2]
print('beat both',wins,'pass',wins>=4 and (crit.low>0).all())
print(pd.DataFrame(attr).query("clock in ['Tplus','MSssl'] and side in ['Tplus','MSssl','Long']"))
print(bands.loc['MSssl'])
guard()
