"""Single exposure. No fabricated fills. PnL in additive basis points per unit notional."""
import pandas as pd
import numpy as np
from .data import development
def select(data,side,scenario='main',extra=0,spread=1.):
    development(data.index)
    assert data.index.is_unique and len(side)==len(data) and np.isin(side,[-1,0,1]).all()
    c=data[[scenario+'_'+k for k in ['status','entry','exit','buy','sell']]].to_numpy()
    ts=data.index.as_unit('ms').asi8
    busy=-1
    log=[]
    for j in np.flatnonzero(side):
        status,en,ex,b,s=c[j]
        if ts[j]<=busy or status==4:continue
        if status==0:
            busy=int(ex)
            cost=-(b+s)/2-3
            r=(b if side[j]>0 else s)-extra-(spread-1)*cost
            log.append((ts[j],side[j],status,en,ex,r,cost))
        elif status==1:
            log.append((ts[j],side[j],status,np.nan,np.nan,np.nan,np.nan))
        else:
            log.append((ts[j],side[j],status,en,np.nan,np.nan,np.nan))
            # Independent research sessions: quarantine day, do not assume liquidation.
            busy=(ts[j]//86400000+1)*86400000-1
    f=pd.DataFrame(log,columns=['decision','side','status','entry','exit','bp','spread'])
    for k in ['decision','entry','exit']:f[k]=pd.to_datetime(f[k],unit='ms',utc=True)
    return f

def metrics(f,days):
    x=f.dropna(subset=['bp'])
    r=x.bp.to_numpy(float)
    daily=x.groupby(x.decision.dt.normalize()).bp.sum().reindex(days,fill_value=0.).astype(float)
    eq=np.r_[0,r.cumsum()]
    streak=0;worst=0
    for v in r:
        streak=streak+1 if v<0 else 0
        worst=max(streak,worst)
    return dict(closed=len(r),miss=int((f.status==1).sum()),unknown=int((f.status>=2).sum()),
         longs=int((x.side==1).sum()),net_bp=float(r.sum()),mean_bp=r.mean() if len(r) else np.nan,
         win_pct=100*np.mean(r>0) if len(r) else np.nan,
         pf=r[r>0].sum()/(-r[r<0].sum()) if (r<0).any() else np.nan,
         drawdown_bp=float((np.maximum.accumulate(eq)-eq).max()),losing_streak=worst,
         sharpe=daily.mean()/daily.std()*np.sqrt(252) if daily.std()>0 else np.nan)
def bootstrap(months):
    rng=np.random.default_rng(17)
    x=np.asarray(months)
    ids=(rng.integers(0,len(x),size=(4000,len(x)//3,1))+np.arange(3))%len(x)
    return np.percentile(x[ids].sum((1,2)),[2.5,97.5])

