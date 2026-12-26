"""Independent price-path audit, including a deterministic sample of nontrades."""
from .r2data import ROOT,Q,load
from .r2fit import inputs,closed,cutoff,ms
import xgboost as xgb
import pandas as pd
import numpy as np
import joblib,json

def audit(sample=False):
    d,y=inputs()
    if not sample:
        logs=pd.read_parquet(Q/'trades.parquet')
        for key,g in logs.groupby('model'):
            assert g.decision.is_monotonic_increasing and g.decision.is_unique
            busy=0
            for r in g.itertuples():
                assert ms(r.decision)>busy
                if r.status==0:
                    assert r.decision<r.entry<r.exit and np.isfinite(r.bp)
                    busy=ms(r.exit)
                elif r.status>1:busy=ms(r.decision.normalize()+pd.Timedelta(days=1))-1
            monthly=pd.read_csv(Q/'monthly.csv',index_col=0)[key]
            assert np.allclose(g.groupby('month').bp.sum().reindex(monthly.index,fill_value=0.),monthly)
        events=logs.decision.unique()
    else:events=y.index[::53]
    months=pd.period_range('2016-01','2025-12',freq='M')
    count=0
    for k,p in enumerate(months):
        ix=events[(events.year==p.year)&(events.month==p.month)]
        if not len(ix):continue
        t,b,a=load(ROOT/'ticks/development'/f'{p}.parquet')
        if k<119 and ms(ix.max())+1920000>=ms((p+1).start_time):
            u,v,w=load(ROOT/'ticks/development'/f'{p+1}.parquet')
            t=np.r_[t,u];b=np.r_[b,v];a=np.r_[a,w]
        for r in y.loc[ix].itertuples():
            m=ms(r.Index)
            i,j=np.searchsorted(t,[m,m+1800000],side='right')
            for side,tag in [(1,'L'),(-1,'S')]:
                count+=1
                status=getattr(r,tag+'status')
                if i==len(t) or t[i]>m+60000:
                    assert status==1;continue
                assert getattr(r,tag+'entry')==t[i]
                price=a[i] if side==1 else b[i]
                path=b if side==1 else a
                scale=20000./(a[i]+b[i])
                delta=(path[i+1:j]-price)*scale*side
                cross=(delta>=1.6*r.risk)|(delta<=-r.risk)
                trigger=i+1+cross.argmax() if cross.any() else None
                when=t[trigger] if trigger is not None else m+1800000
                ex=np.searchsorted(t,when,side='right')
                if ex==len(t) or np.any(np.diff(t[i:ex+1])>120000) or t[ex]-when>60000:
                    assert status in (2,3);continue
                assert status==0 and t[ex]==getattr(r,tag+'exit')
                assert np.isclose(getattr(r,tag+'bp'),side*(path[ex]-price)*scale-3)
                assert getattr(r,tag+'reason')==('time' if trigger is None else ('tp' if delta[cross.argmax()]>0 else 'sl'))
    print('sample' if sample else 'executions',count,'directional checks',flush=True)
    if sample:return
    archive=json.loads((Q/'archive.json').read_text())
    assert archive['train']==closed(y,cutoff(2026)).sum() and archive['valid']==0 and archive['latest']<ms(cutoff(2026))
    pool,old,hmm,cols=joblib.load(Q/'transforms_2025.joblib')
    x=d.iloc[-100:,:68]
    v=pd.concat([x,pool.transform(x)],axis=1)
    importance=[]
    for f in Q.glob('*.ubj'):
        model=xgb.Booster()
        model.load_model(f)
        n=model.num_features()
        pred=model.inplace_predict(v.iloc[:,:n].values)
        assert pred.shape==(100,2) and np.isfinite(pred).all()
        for k,w in model.get_score(importance_type='total_gain').items():
            name=v.columns[int(k[1:])]
            if name.startswith('factor'):name=str(pool.selected[int(name[-3:])])
            importance.append(dict(model=f.stem,feature=name,gain=w))
    table=pd.DataFrame(importance)
    assert table.model.nunique()==8
    table['share']=table.gain/table.groupby('model').gain.transform('sum')
    table.sort_values('share',ascending=False).to_csv(Q/'gain.csv',index=False)
    print('archive ok',archive)
if __name__=='__main__':audit()
