"""Fixed specification. Expanding monthly predictions, yearly frozen transformations."""
import time,json,joblib,psutil
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from .r1data import P
from .data import development,CUT
from .models import make
from .regime import States
from .factors import FormulaPool

def read_inputs():
    files=[P/'inputs'/f'{m}.parquet' for m in pd.period_range('2016-01','2025-12',freq='M')]
    df=pd.concat([pd.read_parquet(f) for f in files])
    development(df.index)
    assert df.index.is_unique and df.index.max()<CUT
    return df

def cutoff(y,m=1):
    return pd.Timestamp(year=y,month=m,day=1,tz='UTC')
def ms(d):return d.value//1000000

def formulas(cols):
    # 128 nonlinear candidates, pair sampling independent of observed performance
    rng=np.random.default_rng(17)
    pairs=[(op,a,b) for i,a in enumerate(cols) for b in cols[:i] for op in ['difference','product','ratio']]
    return [pairs[k] for k in rng.choice(len(pairs),128,replace=False)]

def rank_ic(v,y):
    if len(v)<3 or np.ptp(v)==0 or np.ptp(y)==0:return 0.
    return float(np.corrcoef(rankdata(v),rankdata(y))[0,1])

def factor_search(x,y):
    pool=FormulaPool(k=8,limit=128)
    scores=[]
    years=x.index.year
    for f in formulas(x.columns):
        z=pool.compute(x,f).to_numpy()
        ic=[rank_ic(z[years==k],y[years==k]) for k in np.unique(years)]
        mu=np.mean(ic)
        scores.append(dict(spec=f,avg=mu,sd=np.std(ic),agreement=np.mean(np.sign(ic)==np.sign(mu)),
                           score=abs(mu)-.5*np.std(ic),ic=ic))
    selected=[]
    for row in sorted(scores,key=lambda r:-r['score']):
        v=pool.compute(x,row['spec']).to_numpy()
        if np.ptp(v)>0 and all(abs(np.corrcoef(v,w)[0,1])<.90 for w in selected):
            selected.append(v);pool.selected.append(row['spec'])
        if len(selected)==8:break
    assert len(selected)==8
    for r in scores:r['selected']=r['spec'] in pool.selected
    return pool,scores

def states_fit(x,train):
    # Sample complete history blocks for regime estimation; never connect separated blocks.
    ids=np.flatnonzero(train)
    blocks=[a for a in np.split(ids,np.flatnonzero(np.diff(x.index[ids].as_unit('ms').asi8)!=300000)+1) if len(a)>=24]
    ix=np.concatenate([blocks[k] for k in np.linspace(0,len(blocks)-1,min(100,len(blocks)),dtype=int)])
    assert train[ix].all()
    fitted={}
    for name in ['gmm','hmm']:
        fitted[name]=States(name,3).fit(x.iloc[ix])
    return fitted
def predict_states(s,x):
    if s.kind=='gmm':return s.transform(x).values
    # Parallel independent continuous runs, same forward update as States.transform
    z=s.scaler.transform(x)
    var=s.model.covars_.diagonal(axis1=1,axis2=2).clip(min=1e-10)
    ll=np.stack([-.5*(np.log(v)+(z-m)**2/v).sum(1) for m,v in zip(s.model.means_,var)],axis=1)
    ix=x.index.as_unit('ms').asi8
    cuts=np.r_[0,np.flatnonzero(np.diff(ix)!=300000)+1,len(ix)]
    prob=np.zeros_like(ll)
    starts=cuts[:-1]
    for n in range(max(np.diff(cuts))):
        pos=starts[np.diff(cuts)>n]+n
        prior=s.model.startprob_ if not n else prob[pos-1]@s.model.transmat_
        logp=ll[pos]+np.log(prior.clip(min=1e-300))
        u=np.exp(logp-logp.max(1,keepdims=True))
        prob[pos]=u/u.sum(1,keepdims=True)
    assert np.allclose(prob.sum(1),1)
    return prob[:,s.order]

def year_design(df,year,save):
    a=cutoff(year)
    # use only features and closed training labels for fitting
    x=df.iloc[:,:68]
    y=df[['main_buy','main_sell']].to_numpy()
    train=(df.index<a)&(df.main_status.values==0)&(df.main_exit.values<ms(a))
    ids=np.flatnonzero(train)
    sub=ids[np.random.default_rng(17).choice(len(ids),min(35000,len(ids)),replace=False)]
    sub.sort()
    pool,scores=factor_search(x.iloc[sub],y[sub,0]-y[sub,1])
    factors=pool.transform(x)
    state_inputs=pd.concat([x[['m5_volatility','m5_spread_bp','m5_momentum']],factors],axis=1)
    fitted=states_fit(state_inputs,train)
    valid=np.asarray((df.index>=a)&(df.index<cutoff(year+1))&(df.main_status==0)&(df.main_exit<ms(cutoff(year+1))))
    for r in scores:
        if r['selected'] and valid.any():
            r['future_ic']=rank_ic(pool.compute(x.iloc[valid],r['spec']).values,y[valid,0]-y[valid,1])
    if save:
        (P/f'factors_{year}.json').write_text(json.dumps(scores))
        joblib.dump((pool,fitted,list(x.columns)),P/f'states_{year}.joblib')
    design=pd.concat([x,factors],axis=1)
    for kind,s in fitted.items():
        probs=predict_states(s,state_inputs)
        for k in range(3):design[f'{kind}{k}']=probs[:,k].astype('float32')
    return design

def run():
    start=time.time()
    df=read_inputs()
    df=df.loc[np.isfinite(df.iloc[:,:68]).all(axis=1)&(df.main_status!=4)]
    for year in range(2021,2027):
        final=year==2026  # exclusive cutoff, no 2026 rows
        months=[1] if final else list(range(1,13))
        if all((P/f'fold_{year}_{m:02}.json').exists() for m in months):continue
        d=df.loc[df.index<cutoff(year+1)] if not final else df
        design=year_design(d,year,True)
        v=np.ascontiguousarray(design.values,dtype=np.float32)
        y=d[['main_buy','main_sell']].to_numpy()
        for m in months:
            tag=f'{year}_{m:02}'
            file=P/f'fold_{tag}.json'
            if file.exists():continue
            a=cutoff(year,m);b=a+pd.offsets.MonthBegin()
            tr=(d.main_status.values==0)&(d.main_exit.values<ms(a))&(d.index<a)
            ev=(d.index>=a)&(d.index<b)
            assert tr.sum()>1000 and (ev.any() or final) and np.isfinite(y[tr]).all()
            assert d.main_exit.values[tr].max()<ms(a)
            out=design.loc[ev,design.columns[-6:]].copy()
            out['momentum']=np.sign(design.m5_momentum.loc[ev])
            archive={}
            for name,model,cols,params in [
                ('ridge','ridge',68,{}),('xgb','xgboost',68,dict(n_jobs=3,max_bin=64)),
                ('cat','catboost',68,dict(thread_count=3,border_count=32)),
                ('lgb','lightgbm',68,dict(n_jobs=3,max_bin=63)),
                ('mine','lightgbm',76,dict(n_jobs=3,max_bin=63)),
                ('gmm','lightgbm',79,dict(n_jobs=3,max_bin=63)),
                ('both','lightgbm',82,dict(n_jobs=3,max_bin=63))]:
                model_obj=make(model,**params)
                xtr=np.ascontiguousarray(v[tr,:cols])
                model_obj.fit(xtr,y[tr])
                if final:archive[name]=(cols,model_obj)
                else:
                    pred=model_obj.predict(v[ev,:cols])
                    assert np.isfinite(pred).all()
                    out[name+'_L'],out[name+'_S']=pred.T
                del xtr,model_obj
            if final:joblib.dump((list(design.columns),archive),P/'models_through_2025.joblib')
            else:out.to_parquet(P/f'pred_{tag}.parquet')
            log=dict(cutoff=str(a),train=int(tr.sum()),valid=int(ev.sum()),latest_exit=int(d.main_exit.values[tr].max()),
                     seconds=round(time.time()-start,1),rss_mb=round(psutil.Process().memory_info().rss/1e6))
            file.write_text(json.dumps(log))
            print(tag,log,flush=True)
        del design,v,d
if __name__=='__main__':run()

