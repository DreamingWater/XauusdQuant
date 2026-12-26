"""Predeclared policies and controls, single-position execution and cost diagnostics."""
import numpy as np,pandas as pd
from .r3cal import R,P,Q,timing,result
from .r1risk import select,metrics,bootstrap
from .r2eval import policy,execute

def trade(p,side,rule='model',strict=False):
    early=timing(p,side) if rule=='model' else np.full(len(p),rule=='15')
    z=pd.DataFrame(index=p.index)
    for k in ['status','entry','exit','gap','buy','sell']:
        z['main_'+k]=np.where(early,p['short_'+k],p['main_'+k])
    if strict:z.loc[z.main_gap&(z.main_status==0),'main_status']=3
    f=select(z,side)
    ids=p.index.get_indexer(f.decision)
    f['minutes']=np.where(early[ids],15,30)
    f['gap']=z.main_gap.values[ids]
    f['state']=p.state.values[ids]
    f['cal']=p.cal.values[ids]
    f['raw']=p.raw.values[ids]
    f['fixed']=np.where(f.side==1,p.main_buy.values[ids],p.main_sell.values[ids])
    return f

def evaluate():
    p=pd.read_parquet(R/'signals.parquet')
    months=pd.period_range('2021-01','2025-12',freq='M')
    days=pd.concat([pd.read_parquet(P/'inputs'/f'{m}.parquet',columns=['main_status']) for m in months])
    days=days.index[days.main_status!=4].normalize().unique()
    assert len(p)==293610 and np.array_equal(p.early,timing(p,p.side))
    ix=p.eligible
    main=ix&(p.cal>0)
    side=p.side.values
    records={};requests={}
    for key,mask,rule,rev,strict in [
        ('primary',main,'model',1,False),('strict',main,'model',1,True),
        ('fixed15',main,'15',1,False),('fixed30',main,'30',1,False),
        ('reverse',main,'model',-1,False),('no_opp',p.gate&p.strong&(p.cal>0),'model',1,False),
        ('raw',ix&(p.raw>0),'model',1,False),('unfiltered',ix,'model',1,False),
        ('unfiltered15',ix,'15',1,False),('unfiltered30',ix,'30',1,False),
        ('unfiltered_rev',ix,'model',-1,False),('strict_unfiltered',ix,'model',1,True)]:
        s=np.where(mask,side*rev,0)
        records[key]=trade(p,s,rule,strict)
        requests[key]=np.count_nonzero(s)

    # Replay R2 from saved forecasts. Compare alternative exits with the exact same entry requests.
    old=pd.concat([pd.read_parquet(Q/f'pred_{m.strftime("%Y_%m")}.parquet') for m in months])
    old=old.join(pd.concat([pd.read_parquet(Q/'labels'/f'{m}.parquet') for m in months]))
    assert old.index.equals(p.index)
    old['main_buy']=p.main_buy;old['main_sell']=p.main_sell
    bias=[]
    for key,name in [('pool','pool_margin'),('expert','primary')]:
        s=policy(old,key,1,1)
        k='R2_'+key
        records[k]=execute(old,s)
        requests[k]=np.count_nonzero(s)
        records[k+'_exit']=trade(p,s)
        requests[k+'_exit']=np.count_nonzero(s)
        # Frozen R2 forecasts, residual offset estimated only on prior R2 signals.
        raw=np.maximum(old[key+'L'],old[key+'S'])
        real=np.where(s==1,old.Lbp,old.Sbp)
        for m in months[12:]:
            start=m.start_time.tz_localize('UTC')
            train=(p.index<start-pd.Timedelta(minutes=31))&(s!=0)&np.isfinite(real)
            ev=(p.index>=start)&(p.index<start+pd.offsets.MonthBegin())&(s!=0)&np.isfinite(real)
            correction=(raw[train]-real[train]).sum()/(train.sum()+25)
            for j in np.flatnonzero(ev):
                bias.append(dict(model=k,time=p.index[j],prior=train.sum(),raw=raw.iloc[j],cal=raw.iloc[j]-correction,actual=real[j]))
    pd.DataFrame(bias).to_csv(R/'R2_bias.csv',index=False)
    sums=[];logs=[];annual=[];groups=[];monthly={}
    for key,f in records.items():
        f['model']=key
        f['month']=f.decision.dt.strftime('%Y-%m')
        logs.append(f)
        monthly[key]=f.groupby('month').bp.sum().reindex(months.astype(str),fill_value=0.)
        lo,hi=bootstrap(monthly[key])
        pos=0
        for yr in range(2021,2026):
            row=metrics(f[f.decision.dt.year==yr],days[days.year==yr])
            pos+=int(row['net_bp']>0)
            annual.append(dict(model=key,year=yr,**row))
        met=metrics(f,days)
        net=met['net_bp'];n=met['closed']
        passed=n>=300 and pos>=4 and met['pf']>=1.2 and lo>0 and net-3*n>0 and met['unknown']==0
        sums.append(dict(model=key,requests=requests[key],**met,positive_years=pos,low=lo,high=hi,no_fee=net+3*n,
            double_fee=net-3*n,passed=passed,gaps=f.gap.sum() if 'gap' in f else np.nan))
        for col in ['side','state','minutes']:
            if col in f:
                for val,g in f.groupby(col):
                    groups.append(dict(model=key,group=col,value=val,**metrics(g,days)))
    mon=pd.DataFrame(monthly)
    ref=pd.read_csv(Q/'monthly.csv',index_col=0)
    for k,v in [('R2_pool','pool_margin'),('R2_expert','primary')]:
        assert np.allclose(mon[k],ref[v])
    for k in ['R1_main','R1_XGB']:mon[k]=ref[k]
    pairs=[]
    for key in mon:
        delta=mon.primary-mon[key]
        lo,hi=bootstrap(delta)
        pairs.append(dict(vs=key,delta=delta.sum(),low=lo,high=hi))
    mon.to_csv(R/'monthly.csv')
    for name,rows in [('results',sums),('segments',groups),('annual',annual),('paired',pairs)]:
        pd.DataFrame(rows).to_csv(R/f'{name}.csv',index=False)
    pd.concat([f for f in logs if len(f)],ignore_index=True).to_parquet(R/'trades.parquet')
    print(len(p),len(sums),sum(map(len,logs)))
if __name__=='__main__':evaluate()

