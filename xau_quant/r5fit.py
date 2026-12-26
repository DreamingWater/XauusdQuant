"""Honest leaf distributions. Partition and outcome estimation use separate weeks."""
import time,sys,json,joblib
import numpy as np,pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from .r5data import R,GROUPS,DAY,development
from .r1fit import cutoff,ms
COLS=['ev','win','gain','loss','up','down','q10','q50','q90','es10']
def closed(y,a,h):
    return (y.status.values==0)&(y.exit.values<ms(a))&(y.index.as_unit('ms').asi8+(h+1)*60000<ms(a))
def targets(r):
    return np.column_stack([r.clip(0,5),(-r).clip(0,5),r>.25,r<-.5])
def fit(x,r,partition,seed):
    assert np.isfinite(r).all() and partition.sum()>500 and (~partition).sum()>500
    forest=ExtraTreesRegressor(n_estimators=32,min_samples_leaf=80,max_depth=7,max_features=.45,
        random_state=seed,n_jobs=4,bootstrap=False)
    forest.fit(x[partition],targets(r[partition]))
    ids=np.flatnonzero(~partition)
    ids=ids[np.argsort(r[ids])]
    leaves=forest.apply(x[ids])
    return forest,leaves,r[ids]
def summarize(p,r):
    assert np.allclose(p.sum(1),1,atol=2e-6)
    vals=np.column_stack([r,r>0,r.clip(min=0),(-r).clip(min=0),r>.25,r<-.5])
    means=p@vals
    cdf=p.cumsum(axis=1)
    q=[r[(cdf>=cut).argmax(axis=1)] for cut in (.1,.5,.9)]
    # Fractional final atom gives the mean of the worst tenth of the estimated distribution.
    es=(np.minimum(p,np.maximum(0,.1-(cdf-p)))@r)/.1
    out=np.column_stack([means,*q,es])
    assert np.allclose(out[:,0],out[:,2]-out[:,3]) and np.all(out[:,-1]<=out[:,6]+1e-6)
    return out
def predict(obj,x):
    forest,ref,r=obj
    ev=forest.apply(x)
    result=[]
    groups=[{k:np.flatnonzero(col==k) for k in np.unique(col)} for col in ref.T]
    for start in range(0,len(x),96):
        leaves=ev[start:start+96]
        p=np.zeros((len(leaves),len(r)))
        for col,g in zip(leaves.T,groups):
            for k in np.unique(col):
                i=np.flatnonzero(col==k)
                if k in g:
                    ids=g[k]
                    p[np.ix_(i,ids)]+=1./len(ids)
                else:p[i]+=1./len(r)
        result.append(summarize(p/len(groups),r))
    return np.concatenate(result)
def dataset(name):
    y=pd.read_parquet(R/('event60.parquet' if name=='overlap60' else name+'.parquet'))
    if name!='overlap60':y=y[y.keep]
    development(y.index)
    return y
def run(name):
    start=time.time()
    h=GROUPS[name]
    y=dataset(name)
    x=pd.read_parquet(R/'features.parquet').loc[y.index].copy()
    x['risk']=y.risk
    x['friction']=(x.m5_spread_bp+3)/x.risk
    v=np.ascontiguousarray(x.values,dtype='f4')
    assert np.isfinite(v).all()
    weeks=(y.index.as_unit('ms').asi8//DAY+3)//7
    for m in pd.period_range('2019-01','2026-01',freq='M'):
        final=m.year==2026
        file=R/(name+'_archive.joblib' if final else f'{name}_{m}.parquet')
        if file.exists():continue
        a=cutoff(m.year,m.month)
        tr=closed(y,a,h)
        ev=(y.index>=a)&(y.index<a+pd.offsets.MonthBegin())&y.keep.values
        assert ev.any()!=final
        assert (y.exit.values[tr]<ms(a)).all()
        partition=(weeks[tr]%2)==0
        out=pd.DataFrame(index=y.index[ev]);archive={'columns':list(x.columns),'horizon':h}
        for s,seed in [('buy',17),('sell',31)]:
            r=y[s].values[tr]/y.risk.values[tr]
            obj=fit(v[tr],r,partition,seed)
            if final:archive[s]=obj
            else:
                p=predict(obj,v[ev])
                for j,c in enumerate(COLS):out[s+'_'+c]=p[:,j]
        log=dict(n=int(tr.sum()),structure=int(partition.sum()),leaves=int((~partition).sum()),latest=int(y.exit.values[tr].max()),test=int(ev.sum()),boundary=str(a))
        (R/(name+('_archive' if final else '_'+str(m))+'.json')).write_text(json.dumps(log))
        tmp=file.with_suffix('.tmp')
        if final:joblib.dump(archive,tmp,compress=2)
        else:
            assert np.isfinite(out.values).all()
            out.to_parquet(tmp)
        tmp.replace(file)
        print(name,m,log,round(time.time()-start,1),flush=True)
if __name__=='__main__':
    for name in sys.argv[1:] or GROUPS:run(name)
