"""Post-hoc diagnostic only. Side-conditional prior quantiles, no parameter sweep."""
import numpy as np,pandas as pd
from .r3correct import D
from .r3data import P
from .r3cal import scores,fitmask,cutoff
from . import r3cal
from .r3eval import trade,metrics,bootstrap
def check():
    r3cal.R=D
    history=r3cal.loadset()
    s=scores(history)
    p=pd.read_parquet(D/'signals.parquet')
    months=pd.period_range('2021-01','2025-12',freq='M')
    flags=pd.Series(False,index=p.index)
    thresholds=[]
    for m in months:
        a=cutoff(m.year,m.month)
        tr=fitmask(history,a)&(history.index>=a-pd.DateOffset(months=24))&history.gate.values
        for side in [-1,1]:
            v=s.confidence[tr&(s.side==side)]
            lim=v.quantile(.95)
            ev=(p.index>=a)&(p.index<a+pd.offsets.MonthBegin())&(p.side==side)
            flags.loc[ev]=(p.up.loc[ev]-.5).abs()>=lim
            thresholds.append(dict(month=str(m),side=side,n=len(v),cutoff=lim))
    days=pd.concat([pd.read_parquet(P/'inputs'/f'{m}.parquet',columns=['main_status']) for m in months])
    days=days.index[days.main_status!=4].normalize().unique()
    res=[]
    for name,mask,side in [('same_long',p.eligible,1),('same_short',p.eligible,-1),
                           ('conditional',p.gate&p.quality&flags,p.side),
                           ('conditional_cal',p.gate&p.quality&flags&(p.cal>0),p.side)]:
        signals=np.where(mask,side,0)
        f=trade(p,signals)
        pnl=f.groupby(f.decision.dt.strftime('%Y-%m')).bp.sum().reindex(months.astype(str),fill_value=0.)
        lo,hi=bootstrap(pnl)
        res.append(dict(key=name,n=mask.sum(),buy_signals=(signals>0).sum(),low=lo,high=hi,**metrics(f,days)))
    pd.DataFrame(res).to_csv(D/'direction_check.csv',index=False)
    pd.DataFrame(thresholds).to_csv(D/'side_cutoffs.csv',index=False)
    print(pd.DataFrame(res).round(3).to_string(index=False))
if __name__=='__main__':check()

