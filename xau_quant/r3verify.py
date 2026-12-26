"""Independent verification of all scheduled fills against the development tick files."""
import pandas as pd,numpy as np,json,joblib,xgboost as xgb
from .r3fit import R,P,Q,ROOT,cutoff,ms,fitmask,data,predict_states
from .r3cal import scores
from .r1data import load

def audit():
    p=pd.read_parquet(R/'signals.parquet')
    f=pd.read_parquet(R/'trades.parquet')
    mon=pd.read_csv(R/'monthly.csv',index_col=0)
    sums=pd.read_csv(R/'results.csv').set_index('model')
    for k,row in sums.iterrows():
        h=f[f.model==k]
        assert len(h)==row.closed+row.miss+row.unknown and h.decision.is_unique and h.decision.is_monotonic_increasing
        assert np.allclose(mon[k],h.groupby('month').bp.sum().reindex(mon.index,fill_value=0.))
        busy=-1
        for r in h.itertuples():
            assert ms(r.decision)>busy
            if r.status==0:
                assert r.decision<r.entry<r.exit
                busy=ms(r.exit)
            elif r.status>1:busy=ms(r.decision.normalize()+pd.Timedelta(days=1))-1
    h=f[f.minutes.notna()]
    count=0
    for m,g in h.groupby('month'):
        assert '2021-01'<=m<='2025-12'
        t,b,a=load(ROOT/'ticks/development'/f'{m}.parquet')
        if R.name=='corrected' and m=='2021-03':
            from .r3correct import merge
            t,b,a=merge(t,b,a)
        if m<'2025-12' and ms(g.decision.max())+1860000>t[-1]:
            nxt=pd.Period(m,freq='M')+1
            u,v,w=load(ROOT/'ticks/development'/f'{nxt}.parquet')
            t=np.r_[t,u];b=np.r_[b,v];a=np.r_[a,w]
        for r in g.itertuples():
            d=ms(r.decision);due=d+int(r.minutes)*60000
            i,j=np.searchsorted(t,[d,due],side='right')
            if i==len(t) or t[i]-d>60000:assert r.status==1;continue
            assert ms(r.entry)==t[i]
            if j==len(t) or t[j]-due>60000:assert r.status==2;continue
            gap=np.any(np.diff(t[i:j+1])>120000)
            assert r.gap==gap
            if gap and r.model.startswith('strict'):assert r.status==3;continue
            val=(b[j]-a[i]) if r.side==1 else (b[i]-a[j])
            assert r.status==0 and ms(r.exit)==t[j] and abs(val*2e4/(a[i]+b[i])-3-r.bp)<1e-9
            count+=1
    print('verified scheduled fills',count,'all records',len(f),flush=True)
    x,e=data()
    info=json.loads((R/'archive.json').read_text())
    assert info['valid']==0 and info['latest']<ms(cutoff(2026)) and fitmask(e,cutoff(2026)).sum()==info['train']
    pool,old,hmm,cols=joblib.load(R/'design_2025.joblib')
    x=x.iloc[-200:]
    assert cols==list(x)
    sx=pd.concat([x[['m5_volatility','m5_spread_bp','m5_momentum']],old.transform(x)],axis=1)
    v=np.column_stack([x.values,pool.transform(x).values,predict_states(hmm,sx)]).astype('f4')
    for name in ['opportunity','up','raw','remain']:
        b=xgb.Booster();b.load_model(R/f'{name}.ubj')
        pred=b.inplace_predict(v)
        assert np.isfinite(pred).all() and pred.shape==((200,) if name in ['up','opportunity'] else (200,2))
    reg,op,dr=joblib.load(R/'calibrator.joblib')
    assert np.isfinite(reg.predict(scores(p.tail(200)))).all()
    print('archive verified',info,op,dr)
    limits=pd.read_csv(R/'thresholds.csv')
    assert len(limits)==60 and all(r.latest<ms(pd.Timestamp(r.month+'-01',tz='UTC')) for r in limits.itertuples())
    print('calibration cutoffs verified',len(limits))
if __name__=='__main__':audit()

