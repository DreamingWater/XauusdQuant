"""Monthly purged XGBoost, including pre-validation rolling predictions for calibration."""
import time,json,joblib
import pandas as pd,numpy as np,xgboost as xgb
from .r3data import R,Q,P,ROOT,digest
from .r2fit import inputs,cutoff,ms,predict_states,mine
from .r1fit import states_fit

def data():
    d,y=inputs()
    e=pd.read_parquet(R/'endpoints.parquet')
    assert d.index.equals(e.index)
    return d.iloc[:,:68],e.join(y[['risk','gate']])

def fitmask(e,a):
    return ((e.index.as_unit('ms').asi8+1860000<ms(a))&(e.main_exit.values<ms(a))&
            (e.main_status.values==0)&(e.short_status.values==0))

def design(x,e,yr):
    tr=fitmask(e,cutoff(yr))
    if yr>=2021:
        path=Q/f'transforms_{yr-1}.joblib'
        assert digest(path)==pd.read_csv(Q/'hashes.csv').set_index('file').sha256[str(path.relative_to(ROOT))]
        pool,old,hmm,cols=joblib.load(path)
        assert list(x)==cols
    else:
        ix=np.flatnonzero(tr)
        sub=np.sort(np.random.default_rng(17).choice(ix,35000,replace=False))
        pool,_=mine(x.iloc[sub],(e.main_buy-e.main_sell).values[sub])
        old=pool
    sx=pd.concat([x[['m5_volatility','m5_spread_bp','m5_momentum']],old.transform(x)],axis=1)
    if yr<2021:hmm=states_fit(sx,tr)['hmm']
    probs=predict_states(hmm,sx)
    v=np.column_stack([x.values,pool.transform(x).values,probs]).astype('f4')
    assert np.isfinite(v).all() and v.shape[1]==87
    joblib.dump((pool,old,hmm,list(x)),R/f'design_{yr-1}.joblib')
    return np.ascontiguousarray(v)

def model(x,y,ev,binary=False):
    cfg=dict(objective='binary:logistic' if binary else 'reg:squarederror',max_bin=64,tree_method='hist',
        max_depth=3,min_child_weight=80,eta=.08,reg_lambda=10,seed=17,nthread=6)
    dm=xgb.QuantileDMatrix(x,label=y,nthread=6,max_bin=64)
    b=xgb.train(cfg,dm,num_boost_round=48)
    return b,b.inplace_predict(ev) if len(ev) else None

def run():
    start=time.time()
    features,labels=data()
    for yr in range(2019,2027):
        archive=yr==2026
        if (R/('archive.json' if archive else f'p{yr}-12.parquet')).exists():continue
        e=labels.loc[labels.index.year<=yr]
        v=design(features.iloc[:len(e)],e,yr)
        # The exit score at t is used by a position opened at t-15, never at entry.
        prior=e.index.get_indexer(e.index-pd.Timedelta(minutes=15))
        main=e[['main_buy','main_sell']].values
        short=e[['short_buy','short_sell']].values
        targets={'opportunity':(main.max(1)>.25*e.risk.values).astype('f4'),
                 'up':(main[:,0]>main[:,1]).astype('f4'),'raw':main,'remain':main-short}
        for m in range(1,2 if archive else 13):
            a=cutoff(yr,m);tag=f'{yr}-{m:02}'
            dst=R/f'p{tag}.parquet'
            if dst.exists():continue
            tr=fitmask(e,a)
            ev=(e.index>=a)&(e.index<a+pd.offsets.MonthBegin())
            assert ev.any()!=archive
            out=pd.DataFrame(index=e.index[ev])
            out['state']=v[ev,-3:].argmax(1)
            info=dict(train=int(tr.sum()),valid=int(ev.sum()),latest=int(e.main_exit.values[tr].max()),boundary=str(a))
            for name,y in targets.items():
                if name=='remain':
                    ix=np.flatnonzero((prior>=0)&tr[prior])
                    label=y[prior[ix]]
                    assert (e.index[ix]<a).all()
                    info['exit_train']=len(ix)
                else:ix=tr;label=y[tr]
                assert np.isfinite(label).all()
                b,p=model(v[ix],label.astype('f4'),v[ev],label.ndim==1)
                if archive:b.save_model(R/(name+'.ubj'))
                elif label.ndim==1:out[name]=p
                else:out[name+'L'],out[name+'S']=p.T
            assert np.isfinite(out.values).all()
            (R/('archive.json' if archive else tag+'.json')).write_text(json.dumps(info))
            if not archive:
                tmp=dst.with_suffix('.tmp')
                out.to_parquet(tmp);tmp.replace(dst)
            print(tag,info,round(time.time()-start,1),flush=True)
if __name__=='__main__':run()
