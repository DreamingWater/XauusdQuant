"""Prior-only residual and return calibration. Never use the exit score for opening."""
import joblib,json
import pandas as pd,numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from .r3fit import R,P,Q,cutoff,ms,fitmask

def scores(d):
    side=np.sign(d.up.values-.5)
    conf=np.abs(d.up.values-.5)
    raw=np.where(side>0,d.rawL,d.rawS)
    return pd.DataFrame(dict(raw=raw,opportunity=d.opportunity,confidence=conf,
        side=side,risk=d.risk,interaction=conf*d.risk,high=(d.state==2).astype(int)),index=d.index)

def timing(d,side):
    future=d[['remainL','remainS']].reindex(d.index+pd.Timedelta(minutes=15))
    more=np.where(side>0,future.remainL,future.remainS)
    return more<0

def result(d,side,early):
    return np.where(early,np.where(side>0,d.short_buy,d.short_sell),np.where(side>0,d.main_buy,d.main_sell))

def loadset(end='2025-12'):
    assert '2020-12'<=end<='2025-12'
    e=pd.read_parquet(R/'endpoints.parquet')
    months=pd.period_range('2019-01',end,freq='M')
    pred=[]
    for m in months:
        a=cutoff(m.year,m.month)
        f=pd.read_parquet(R/f'p{m}.parquet')
        log=json.loads((R/f'{m}.json').read_text())
        assert log['latest']<ms(a) and log['valid']==len(f) and log['train']==fitmask(e,a).sum()
        assert f.index.equals(e.index[(e.index>=a)&(e.index<a+pd.offsets.MonthBegin())])
        assert f.up.between(0,1).all() and f.opportunity.between(0,1).all()
        pred.append(f)
    y=pd.concat([pd.read_parquet(Q/'labels'/f'{m}.parquet',columns=['gate','risk']) for m in months])
    p=pd.concat(pred)
    assert p.index.equals(y.index)
    return p.join(e).join(y)

def calibrate(d,end='2025-12'):
    s=scores(d)
    early=timing(d,s.side)
    actual=result(d,s.side,early)
    out=[];log=[]
    periods=pd.period_range('2021-01',end,freq='M')
    if end=='2025-12':periods=periods.append(pd.PeriodIndex(['2026-01'],freq='M'))
    for m in periods:
        a=cutoff(m.year,m.month)
        tr=fitmask(d,a)&(d.index>=a-pd.DateOffset(months=24))&d.gate.values
        ev=(d.index>=a)&(d.index<a+pd.offsets.MonthBegin())
        assert np.isfinite(actual[tr]).all() and tr.sum()>500
        v=s.loc[tr]
        floor=v.opportunity.quantile(.75);strength=v.confidence.quantile(.95)
        reg=make_pipeline(StandardScaler(),Ridge(alpha=500))
        reg.fit(v,actual[tr])
        if a.year==2026:
            assert not ev.any()
            joblib.dump((reg,floor,strength),R/'calibrator.joblib')
            break
        p=d.loc[ev].copy()
        p['raw']=s.raw[ev];p['side']=s.side[ev];p['early']=early[ev]
        p['actual']=actual[ev]
        p['quality']=s.opportunity[ev]>=floor
        p['strong']=s.confidence[ev]>=strength
        p['cal']=reg.predict(s.loc[ev])
        p['eligible']=p.gate&p.quality&p.strong
        out.append(p)
        log.append(dict(month=str(m),n=tr.sum(),latest=d.main_exit.values[tr].max(),opp=floor,confidence=strength))
    return pd.concat(out),pd.DataFrame(log)

def run():
    p,log=calibrate(loadset())
    assert len(p)==293610
    log.to_csv(R/'thresholds.csv',index=False)
    p.to_parquet(R/'signals.parquet')
    print(len(p),p.eligible.sum(),(p.eligible&(p.cal>0)).sum())
if __name__=='__main__':run()
