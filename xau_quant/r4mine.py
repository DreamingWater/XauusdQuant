"""Deterministic cross-market interactions. Selection on past directional IC only."""
import json
import numpy as np,pandas as pd
from scipy.stats import rankdata
from .r4fit import trainmask,cutoff,R

def candidates(x):
    ext=list(x.columns[68:])
    base=['m5_momentum','m1_return_bp','m5_return_bp','m15_return_bp','m15_momentum',
          'tick_imbalance','m5_efficiency6','m5_drift12','m15_drift6','m5_spread_bp','m5_risk12',
          'm15_risk6','tick_spread','time_cos','time_sin','m1_drift6','m5_positive6']
    specs=[(op,a,b) for a in ext for b in base+ext if a!=b for op in ('spread','cross','scaled')]
    # Draw from unique expressions, excluding symmetric duplicates.
    specs=[q for q in specs if q[2] in base or q[0]=='scaled' or q[1]>q[2]]
    ids=np.random.default_rng(41).choice(len(specs),256,replace=False)
    return [specs[k] for k in ids]

def compute(x,f):
    op,a,b=f
    u=x[a].values;v=x[b].values
    if op=='spread':return u-v
    if op=='cross':return u*v
    if op=='scaled':return u/(1+np.abs(v))
    raise ValueError(op)
def ranks(v):
    r=rankdata(v,axis=0)
    r-=r.mean(axis=0)
    return r/np.sqrt((r*r).sum(axis=0)).clip(min=1e-10)
def select(x,y,yr,h):
    tr=trainmask(y,cutoff(yr),h)
    ids=np.flatnonzero(tr&np.isfinite(x.iloc[:,68:].values).all(1))
    sub=np.sort(np.random.default_rng(41).choice(ids,min(len(ids),32000),replace=False))
    v=x.iloc[sub]
    assert len(v)>15000 and v.index.year.max()<yr
    target=(y.buy.values[sub]-y.sell.values[sub])
    specs=candidates(x)
    values=np.column_stack([compute(v,f) for f in specs])
    assert np.isfinite(values).all()
    stats=[]
    for k in v.index.year.unique():
        ix=v.index.year==k
        stats.append(ranks(target[ix])@ranks(values[ix]))
    ic=np.stack(stats)
    score=np.abs(ic.mean(0))-.5*ic.std(0)
    corr=np.corrcoef(values.T)
    use=[]
    for j in np.argsort(-score,kind='stable'):
        if np.isfinite(corr[j,j]) and all(abs(corr[j,i])<.9 for i in use):use.append(int(j))
        if len(use)==12:break
    assert len(use)==12
    table=pd.DataFrame(dict(spec=[json.dumps(f) for f in specs],avg=ic.mean(0),sd=ic.std(0),score=score,
                            chosen=[use.index(i)+1 if i in use else 0 for i in range(len(specs))]))
    table.to_csv(R/f'mining_{yr-1}_{h}.csv',index=False)
    return [specs[i] for i in use]
def add(x,y,yr,h):
    chosen=select(x,y,yr,h)
    return np.ascontiguousarray(np.column_stack([x.values]+[compute(x,f) for f in chosen]),dtype='f4')
def validate():
    d=pd.read_parquet(R/'gold.parquet')
    x=d.iloc[:,:68].join(pd.read_parquet(R/'macro.parquet')).join(pd.read_parquet(R/'spot.parquet'))
    from .r4fit import H,getlabels
    rows=[]
    for h in H:
        y=getlabels(d,h)
        for yr in range(2021,2026):
            ok=(y.index.year==yr)&trainmask(y,cutoff(yr+1),h)
            f=pd.read_csv(R/f'mining_{yr-1}_{h}.csv')
            z=x.loc[ok];target=(y.buy-y.sell).values[ok]
            for r in f[f.chosen>0].itertuples():
                w=compute(z,json.loads(r.spec));mask=np.isfinite(w)
                ic=ranks(target[mask])@ranks(w[mask])
                rows.append(dict(h=h,year=yr,spec=r.spec,n=mask.sum(),historical=r.avg,actual=ic,aligned=np.sign(r.avg)*ic))
    pd.DataFrame(rows).to_csv(R/'factors.csv',index=False)
if __name__=='__main__':validate()
