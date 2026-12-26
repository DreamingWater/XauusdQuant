"""Frozen evaluation for rules and strictly forward ML filters."""
import numpy as np,pandas as pd
from .r6signals import R,NAMES,MONTHS
from .r4eval import days
from .r1risk import metrics,bootstrap
def stamp(x):
    f=x.reset_index().copy()
    f['month']=f.decision.dt.strftime('%Y-%m')
    return f
def report(x,tag,start=2021,books=None):
    f=stamp(x)
    f=f[f.decision.dt.year>=start]
    months=MONTHS[MONTHS.year>=start].astype(str)
    calendar=days() if start==2021 else pd.read_parquet(R/'signals.parquet',columns=['price']).index.normalize().unique()
    totals=[];annual=[];by=[];monthly={}
    for k in books or sorted(f.book.unique()):
        g=f[f.book==k]
        assert g.decision.is_unique and g.decision.is_monotonic_increasing
        assert np.array_equal(g.bp.notna(),g.status==0)
        met=metrics(g,calendar)
        pnl=g.groupby('month').bp.sum().reindex(months,fill_value=0.)
        monthly[k]=pnl;low,high=bootstrap(pnl)
        pos=0
        for yr in range(start,2026):
            a=metrics(g[g.decision.dt.year==yr],calendar[calendar.year==yr])
            pos+=int(a['net_bp']>0)
            annual.append(dict(book=k,year=yr,**a))
        for field in ['side','branch','reason']:
            for val,w in g.groupby(field):
                by.append(dict(book=k,field=field,value=val,**metrics(w,calendar)))
        net=met['net_bp'];n=met['closed']
        passed=n>=300 and pos>=4 and met['pf']>=1.2 and low>0 and net-3*n>0 and met['unknown']==0
        live=g[g.status==0]
        totals.append(dict(book=k,orders=len(g),**met,positive_years=pos,low=low,high=high,passed=passed if start==2021 else None,
            no_fee=net+3*n,double_fee=net-3*n,drop_top5=net-live.bp.nlargest(5).sum(),exclude_best=net-pnl.groupby(pnl.index.str[:4]).sum().max(),
            gap_closed=live.gap.sum(),no_gap=live.loc[~live.gap,'bp'].sum(),
            active_months=live.month.nunique()))
    for file,ls in [('results',totals),('annual',annual),('segments',by)]:
        pd.DataFrame(ls).to_csv(R/f'{tag}_{file}.csv',index=False)
    pd.DataFrame(monthly).to_csv(R/f'{tag}_monthly.csv')
    return pd.DataFrame(totals)
def raw():
    f=pd.read_parquet(R/'execution.parquet')
    report(f,'decade',2016)
    tab=report(f,'base')
    print(tab[['book','orders','closed','unknown','net_bp','pf','positive_years','passed']].round(3).to_string(index=False))
    print('primary passes',tab[tab.book.isin(NAMES)&tab.passed].book.tolist())
if __name__=='__main__':raw()

