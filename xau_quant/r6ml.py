"""Quarterly forward-only trade filters. Models cannot change entry time, side or exit."""
import numpy as np,pandas as pd,json,time,joblib
from sklearn.ensemble import ExtraTreesRegressor
from .r6signals import R,NAMES,ROOT,digest,development
from .r6metrics import report,bootstrap
from .r1fit import cutoff,ms
BOOKS=NAMES+['A','B']
POLICIES=['positive','half','quarter','adaptive']
def features(g,x):
    a=x.loc[g.index].copy()
    a['side']=g.side
    a['pending']=g.limit_order.astype(float)
    a['atr_bp']=g.atr/g.price*10000
    a['limit_distance']=((g.price-g.limit)*g.side/g.atr).fillna(0.)
    a['target5_atr']=5/g.atr
    a['box_atr']=(g.boxwidth/g.atr).fillna(0.)
    for k in ['m5_return_bp','m5_momentum','m15_momentum','tick_imbalance','m5_efficiency6','m15_efficiency6','xag3','dxy1']:
        a['signed_'+k]=a[k]*g.side
    assert np.isfinite(a.values).all()
    return a
def matured(g,a):
    return (g.status.values==0)&(g.exit.values<ms(a))&((g.index.as_unit('ms').asi8+(g.window.values+1)*60000)<ms(a))
def choose(scores,pnl,ix,a):
    assert np.all(ix<a) and np.isfinite(pnl).all() and np.isfinite(scores).all()
    half,q=np.quantile(scores,[.5,.75]) if len(scores) else (np.inf,np.inf)
    candidates=dict(all=-1e20,positive=0.,half=half,quarter=q)
    hist=pd.Series(pnl,index=ix)
    grid=pd.date_range(a-pd.DateOffset(months=24),periods=24,freq='MS')
    best=0;pick='cash';stats=[]
    for k,cut in candidates.items():
        v=hist[scores>cut]
        z=v.resample('MS').sum().reindex(grid,fill_value=0.) if len(v) else pd.Series(0.,index=grid)
        active=v.index.strftime('%Y-%m').nunique()
        utility=z.sum()-np.sqrt(24)*z.std()
        qualify=len(v)>=30 and active>=6 and z.iloc[:12].sum()>0 and z.iloc[12:].sum()>0
        if qualify and utility>best:pick=k;best=utility
        stats.append(dict(candidate=k,n=len(v),active=active,net=z.sum(),first=z.iloc[:12].sum(),last=z.iloc[12:].sum(),utility=utility,qualify=qualify))
    return dict(positive=0.,half=half,quarter=q,adaptive=candidates.get(pick,1e20)),pick,stats
def run():
    base=pd.read_csv(R/'base_results.csv')
    assert len(base)==19 and set(NAMES).issubset(set(base.book))
    print('rules evaluated first',base[base.passed].book.tolist(),flush=True)
    f=pd.read_parquet(R/'execution.parquet')
    xf=ROOT/'r5_run/features.parquet'
    assert digest(xf)=='307fa73e29ec88c971d4014914e4dde02dc0bc638be3e8faa3b91b270663b776'
    x=pd.read_parquet(xf)
    development(x.index)
    logs=[];selections=[];trades=[];all_scores=[]
    start=time.time()
    for k in BOOKS:
        g=f[f.book==k].copy()
        assert g.index.is_unique and g.index.is_monotonic_increasing
        a=features(g,x)
        v=a.to_numpy(dtype='f4')
        pred=np.full(len(g),np.nan)
        flags={p:np.zeros(len(g),bool) for p in POLICIES}
        for date in pd.date_range('2019-01-01','2026-01-01',tz='UTC',freq='QS'):
            tr=matured(g,date)
            test=(g.index>=date)&(g.index<date+pd.DateOffset(months=3))
            assert tr.sum()>=50 and not (tr&test).any()
            model=ExtraTreesRegressor(n_estimators=64,max_depth=5,min_samples_leaf=max(12,min(80,int(tr.sum()*.04))),
                max_features=.4,n_jobs=3,random_state=61)
            model.fit(v[tr],g.bp.values[tr])
            if test.any():pred[test]=model.predict(v[test])
            log=dict(book=k,cutoff=str(date),train=tr.sum(),latest=g.exit.values[tr].max(),valid=test.sum())
            if date.year>=2021:
                use=tr&(g.index>=date-pd.DateOffset(months=24))
                cuts,pick,stats=choose(pred[use],g.bp.values[use],g.index[use],date)
                log.update(cuts);log.update(selected=pick,calibration=use.sum())
                selections.extend(dict(book=k,cutoff=str(date),**s) for s in stats)
                for p,c in cuts.items():flags[p][test]=pred[test]>c
                if date.year==2026:
                    assert not test.any()
                    joblib.dump((model,list(a.columns),cuts),R/f'{k}.joblib',compress=2)
            logs.append(log)
        assert np.isfinite(pred[g.index.year>=2019]).all()
        g['forecast']=pred
        for key,flag in flags.items():
            g[key]=flag
            if flag.any():trades.append(g.loc[flag].assign(book=k+'_'+key))
        all_scores.append(g.loc[g.index.year>=2019])
        print(k,int(flags['adaptive'].sum()),round(time.time()-start,1),flush=True)
    pd.DataFrame(logs).to_csv(R/'folds.csv',index=False)
    pd.DataFrame(selections).to_csv(R/'optimization.csv',index=False)
    pd.concat(all_scores).to_parquet(R/'forecasts.parquet')
    t=pd.concat(trades)
    t.to_parquet(R/'filtered.parquet')
    out=report(t,'ml',books=[k+'_'+p for k in BOOKS for p in POLICIES])
    print(out.loc[out.passed,'book'].tolist())
if __name__=='__main__':run()
