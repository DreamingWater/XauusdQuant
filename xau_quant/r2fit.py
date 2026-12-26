"""Expanding XGBoost experiments. Frozen past-only transformations per year."""
import joblib,json,time
import numpy as np
import pandas as pd
import xgboost as xgb
from .r2data import P,Q,ROOT,digest,development
from .r1fit import read_inputs,cutoff,ms,formulas,rank_ic,predict_states,FormulaPool

def mine(x,y):
    pool=FormulaPool(k=16,limit=512)
    names=x.columns
    specs=formulas(names)
    rest=[(op,a,b) for i,a in enumerate(names) for b in names[:i] for op in ('difference','product','ratio') if (op,a,b) not in specs]
    specs+= [rest[i] for i in np.random.default_rng(91).choice(len(rest),384,replace=False)]
    ids=[np.flatnonzero(x.index.year==k) for k in x.index.year.unique()]
    rows=[]
    for spec in specs:
        z=pool.compute(x,spec).values
        ic=[rank_ic(z[ix],y[ix]) for ix in ids]
        rows.append(dict(spec=spec,ic=np.mean(ic),sd=np.std(ic),score=abs(np.mean(ic))-.5*np.std(ic)))
    chosen=[]
    for row in sorted(rows,key=lambda r:-r['score']):
        v=pool.compute(x,row['spec']).values
        if np.ptp(v)>0 and all(abs(np.corrcoef(v,w)[0,1])<.9 for w in chosen):
            pool.selected.append(row['spec']);chosen.append(v)
        if len(chosen)==16:break
    assert len(pool.selected)==16
    for r in rows:r['selected']=r['spec'] in pool.selected
    return pool,rows

def closed(y,a):
    return ((y.Lstatus.values==0)&(y.Sstatus.values==0)&(y.Lexit.values<ms(a))&
            (y.Sexit.values<ms(a))&(y.index.as_unit('ms').asi8+1860000<ms(a)))

def design(x,y,year,target):
    ids=np.flatnonzero(closed(y,cutoff(year)))
    sub=np.sort(np.random.default_rng(17).choice(ids,min(35000,len(ids)),replace=False))
    pool,rows=mine(x.iloc[sub],target[sub,0]-target[sub,1])
    sf=P/f'states_{year}.joblib'
    hashes=pd.read_csv(P/'hashes.csv').set_index('file').sha256
    assert digest(sf)==hashes[str(sf.relative_to(ROOT))]
    old,models,cols=joblib.load(sf)
    assert list(x.columns)==cols
    sx=pd.concat([x[['m5_volatility','m5_spread_bp','m5_momentum']],old.transform(x)],axis=1)
    probs=predict_states(models['hmm'],sx)
    state=probs.argmax(1)
    if year<2026:
        ref=pd.concat([pd.read_parquet(P/f'pred_{year}_{m:02}.parquet') for m in range(1,13)])
        assert x.index[x.index.year==year].equals(ref.index)
        assert np.allclose(probs[x.index.year==year],ref[['hmm0','hmm1','hmm2']],atol=1e-6)
        valid=closed(y,cutoff(year+1))&(x.index.year==year)
        for r in rows:
            if r['selected']:r['validation']=rank_ic(pool.compute(x.loc[valid],r['spec']).values,target[valid,0]-target[valid,1])
    pd.DataFrame(rows).to_csv(Q/f'mining_{year-1}.csv',index=False)
    joblib.dump((pool,old,models['hmm'],cols),Q/f'transforms_{year-1}.joblib')
    return np.ascontiguousarray(pd.concat([x,pool.transform(x)],axis=1).values,dtype='f4'),state

def train(v,y,ev,depth):
    cfg=dict(objective='reg:squarederror',tree_method='hist',max_bin=64,nthread=6,max_depth=depth,
             eta=.08,min_child_weight=40,reg_lambda=20 if depth==2 else 1,seed=17)
    dm=xgb.QuantileDMatrix(v,label=y,max_bin=64,nthread=6)
    model=xgb.train(cfg,dm,num_boost_round=64)
    return model,model.inplace_predict(ev) if len(ev) else None

def inputs():
    d=read_inputs()
    d=d.loc[(d.main_status!=4)&np.isfinite(d.iloc[:,:68]).all(axis=1)]
    y=pd.concat([pd.read_parquet(Q/'labels'/f'{p}.parquet') for p in pd.period_range('2016-01','2025-12',freq='M')])
    development(y.index)
    assert d.index.equals(y.index) and len(d)==579143
    return d,y

def run():
    start=time.time()
    d,labels=inputs()
    for year in range(2021,2027):
        final=year==2026
        if (Q/('archive.json' if final else f'pred_{year}_12.parquet')).exists():continue
        y=labels.loc[labels.index.year<=min(2025,year)]
        target=y[['Lbp','Sbp']].values.astype('f4')
        v,state=design(d.iloc[:len(y),:68],y,year,target)
        for m in range(1,2 if final else 13):
            a=cutoff(year,m)
            tag=f'{year}_{m:02}'
            dst=Q/f'pred_{tag}.parquet'
            if not final and dst.exists():continue
            tr=closed(y,a)
            ev=(y.index>=a)&(y.index<a+pd.offsets.MonthBegin())
            assert np.isfinite(target[tr]).all() and ev.any()!=final
            out=pd.DataFrame({'state':state[ev]},index=y.index[ev])
            info=dict(cutoff=str(a),latest=int(y.loc[tr,['Lexit','Sexit']].values.max()),train=int(tr.sum()),valid=int(ev.sum()))
            for name,n,depth in [('base',68,4),('pool',84,4),('expert',84,4),('shallow',84,2)]:
                pred=np.full((ev.sum(),2),np.nan)
                for s in ([0,1,2] if name in ('expert','shallow') else [-1]):
                    mask=(state==s) if s>=0 else np.ones(len(y),bool)
                    fit=tr&mask
                    assert fit.sum()>100
                    info[str(s)]=int(fit.sum())
                    model,p=train(v[fit,:n],target[fit],v[ev&mask,:n],depth)
                    if final:model.save_model(Q/f'{name}_{s}.ubj')
                    elif p is not None:pred[mask[ev]]=p
                assert np.isfinite(pred).all()
                out[name+'L'],out[name+'S']=pred.T
            (Q/('archive.json' if final else tag+'.json')).write_text(json.dumps(info))
            if not final:
                tmp=dst.with_suffix('.tmp')
                out.to_parquet(tmp);tmp.replace(dst)
            print(tag,info,round(time.time()-start,1),flush=True)
if __name__=='__main__':run()
