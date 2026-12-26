"""Secondary diagnostic only: prior 24-month top decile without a positive-EV requirement."""
import pandas as pd,numpy as np
from .r5eval import read,R,GROUPS,VAL,days,cutoff,closed,select,bootstrap,metrics
def check():
    records=[];trades=[];mon={}
    calendar=days()
    for name,h in GROUPS.items():
        d=read(name)
        ev=np.maximum(d.buy_ev,d.sell_ev)*d.risk
        side=np.sign(d.buy_ev-d.sell_ev)
        orders=np.zeros(len(d),int)
        for m in VAL:
            a=cutoff(m.year,m.month)
            train=closed(d,a,h)&(d.index>=a-pd.DateOffset(months=24))
            test=(d.index>=a)&(d.index<a+pd.offsets.MonthBegin())
            ok=test&(ev.values>ev[train].quantile(.9))
            orders[ok]=side.values[ok]
        for key,trade in [('score',orders),('reverse',-orders),('long',abs(orders)),('short',-abs(orders))]:
            f=select(d[['status','entry','exit','buy','sell']].add_prefix('main_'),trade)
            assert len(f)==np.count_nonzero(orders)
            f['model']=name+'_'+key
            f['predicted_best']=ev.loc[f.decision].values
            f['month']=f.decision.dt.strftime('%Y-%m')
            trades.append(f)
            pnl=f.groupby('month').bp.sum().reindex(VAL.astype(str),fill_value=0.)
            mon[name+'_'+key]=pnl
            lo,hi=bootstrap(pnl)
            m=metrics(f,calendar)
            records.append(dict(name=name,key=key,**m,low=lo,high=hi,positive_years=(pnl.groupby(pnl.index.str[:4]).sum()>0).sum(),
                no_fee=m['net_bp']+3*m['closed'],double_fee=m['net_bp']-3*m['closed'],
                estimate=f.loc[f.status==0,'predicted_best'].mean() if key=='score' else np.nan))
    pd.concat(trades,ignore_index=True).to_parquet(R/'top_trades.parquet')
    pd.DataFrame(records).to_csv(R/'top.csv',index=False)
    pd.DataFrame(mon).to_csv(R/'top_monthly.csv')
    print(pd.DataFrame(records).query("key=='score'").round(3).to_string(index=False))
if __name__=='__main__':check()
