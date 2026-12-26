"""Verify artifacts, recompute realized PnL, summarize state and out-of-sample predictions."""
import json,sys,platform,importlib.metadata
import numpy as np,pandas as pd
from .r1data import P,ROOT
from .data import digest
def verify():
    metrics=pd.read_csv(P/'results.csv').set_index('model')
    m=pd.read_csv(P/'monthly.csv',index_col=0)
    logs=pd.read_parquet(P/'trades.parquet')
    assert len(m)==60 and len(metrics)==11
    for name,r in metrics.iterrows():
        g=logs.loc[(logs.model==name)&(logs.status==0)].copy()
        assert len(g)==r.closed and np.isclose(g.bp.sum(),r.net_bp) and np.isclose(m[name].sum(),r.net_bp)
        assert (g.entry>g.decision).all() and (g.exit>g.entry).all()
        assert (g.entry.iloc[1:].values>g.exit.iloc[:-1].values).all()
    parts=[]; hashes=[];counts=[]
    for month in pd.period_range('2016-01','2025-12',freq='M'):
        d=pd.read_parquet(P/'inputs'/f'{month}.parquet')
        complete=(d.main_status!=4)&d.iloc[:,:68].notna().all(axis=1)
        counts.append(dict(month=str(month),all_rows=len(d),eligible=int((d.main_status!=4).sum()),features=int(complete.sum()),
            labels=int((complete&(d.main_status==0)).sum())))
        if month.year<2021:continue
        z=pd.read_parquet(P/f"pred_{month.strftime('%Y_%m')}.parquet").join(pd.read_parquet(P/f'deep_{month}.parquet'))
        assert len(z)==complete.sum() and z.index.equals(d.index[complete])
        for k in ['hmm','gmm']:
            probs=z[[k+str(i) for i in range(3)]]
            assert np.allclose(probs.sum(axis=1),1)
            z[k]=probs.values.argmax(1)
        z['vol']=d.m5_volatility
        z['spread']=d.m5_spread_bp
        z['dir']=(d.main_buy-d.main_sell)*.5
        z['roundtrip']=-(d.main_buy+d.main_sell)*.5
        z['abs_move']=z.dir.abs()
        z['forecast']=z[['both_L','both_S']].max(axis=1)
        z['result']=np.where(z.both_L>z.both_S,d.main_buy.reindex(z.index),d.main_sell.reindex(z.index))
        parts.append(z)
        sample=logs[logs.decision.dt.strftime('%Y-%m')==str(month)]
        if len(sample):
            obs=d.reindex(sample.decision)
            assert np.array_equal(obs.main_status.values,sample.status.values)
            assert np.allclose(np.where(sample.side==1,obs.main_buy,obs.main_sell),sample.bp,equal_nan=True)
    pd.DataFrame(counts).to_csv(P/'sample_counts.csv',index=False)
    z=pd.concat(parts)
    z.groupby('hmm')[['vol','spread','abs_move','roundtrip','forecast','result']].agg(['mean','size']).to_csv(P/'state_detail.csv')
    z.groupby('hmm').agg(rows=('vol','size'),vol=('vol','mean'),spread=('spread','mean'),abs_move=('abs_move','mean'),
                         roundtrip=('roundtrip','mean'),forecast=('forecast','mean'),result=('result','mean')).to_csv(P/'states.csv')
    z.groupby(pd.qcut(z.forecast.rank(method='first'),10,labels=False)).agg(n=('result','count'),pred=('forecast','mean'),
                       actual=('result','mean')).to_csv(P/'calibration.csv')
    files=list((ROOT/'xau_quant').glob('*.py'))+list((ROOT/'xau_tests').glob('*.py'))+[ROOT/'R1_QA/train_2016_2025.csv']
    files+=list((P/'inputs').glob('*.parquet'))+[f for f in P.iterdir() if f.is_file() and f.name!='hashes.csv']
    pd.DataFrame([dict(file=str(f.relative_to(ROOT)),sha256=digest(f)) for f in files]).to_csv(P/'hashes.csv',index=False)
    print('verified',len(z),len(logs),len(files))
if __name__=='__main__':verify()

