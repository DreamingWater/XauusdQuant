"""Development validation only. Includes all missing predictions and execution exceptions."""
import pandas as pd, numpy as np, json,hashlib,sys
from .r1data import P,ROOT
from .data import digest,development
from .r1risk import select,metrics,bootstrap
def evaluate(end='2025-12',deep=True):
    folds=pd.period_range('2021-01',end,freq='M')
    assert folds[-1].year<=2025
    dest=P if len(folds)==60 else P/'audit_sample'
    dest.mkdir(exist_ok=True)
    rows=[]
    for m in folds:
        tag=m.strftime('%Y_%m')
        df=pd.read_parquet(P/'inputs'/f'{m}.parquet')
        px=pd.read_parquet(P/f'pred_{tag}.parquet')
        log=json.loads((P/f'fold_{tag}.json').read_text())
        assert log['latest_exit']<m.start_time.value//1000000 and len(px)==log['valid']
        idx=df.index[(df.main_status!=4)&df.iloc[:,:68].notna().all(axis=1)]
        assert px.index.equals(idx) and not px.isna().any().any()
        if deep:
            dx=pd.read_parquet(P/f'deep_{m}.parquet')
            assert dx.index.isin(idx).all() and not dx.isna().any().any()
            px=px.join(dx)
        rows.append(df.iloc[:,68:].join(px))
    d=pd.concat(rows);del rows
    development(d.index)
    assert d.index.is_unique
    d=d.loc[d.main_status!=4].copy()
    days=d.index.normalize().unique()
    months=days.strftime('%Y-%m').unique()
    assert len(months)==len(folds)
    for s in ['L','S']:d['ensemble_'+s]=d[[n+'_'+s for n in ('xgb','cat','lgb')]].mean(axis=1)
    d['state']=d[['hmm0','hmm1','hmm2']].fillna(-1).values.argmax(1)
    d['year']=d.index.year
    d['month']=d.index.strftime('%Y-%m')
    d.groupby('year').agg(candidates=('state','size'),complete=('momentum','count'),closed=('main_status',lambda z:(z==0).sum()),
                             missing_entry=('main_status',lambda z:(z==1).sum()),missing_exit=('main_status',lambda z:(z==2).sum()),
                             path_gap=('main_status',lambda z:(z==3).sum())).to_csv(dest/'coverage.csv')
    models=['momentum','ridge','xgb','cat','lgb','mine','gmm','both','ensemble']+(['lstm','transformer'] if deep else [])
    full=[]; annual=[];monthly=[];stress=[];by=[];common=[];logs=[]
    for name in models:
        if name=='momentum':
            side=d.momentum.fillna(0).to_numpy()
            available=d.momentum.notna()
        else:
            l,r=d[name+'_L'],d[name+'_S']
            side=np.where((l>0)|(r>0),np.sign(l-r),0)
            available=l.notna()
        frame=select(d,side)
        frame['model']=name
        frame['state']=d.state.reindex(frame.decision).values
        frame['month']=frame.decision.dt.strftime('%Y-%m')
        logs.append(frame)
        pnl=frame.groupby('month').bp.sum().reindex(months,fill_value=0.)
        lo,hi=bootstrap(pnl)
        for month,val in pnl.items():monthly.append(dict(month=month,model=name,net_bp=val))
        met=metrics(frame,days)
        positive=0
        for year in sorted(set(days.year)):
            sub=frame[frame.decision.dt.year==year]
            vals=metrics(sub,days[days.year==year]);positive+=int(vals['net_bp']>0)
            annual.append(dict(model=name,year=year,**vals))
        for col in ['state','side']:
            for key,sub in frame.groupby(col):
                by.append(dict(model=name,group=col,value=key,**metrics(sub,days)))
        ic=np.nan
        if name!='momentum':
            ok=available & (d.main_status==0)
            ic=(l-r)[ok].corr((d.main_buy-d.main_sell)[ok],method='spearman')
        full.append(dict(model=name,forecasts=available.sum(),requests=(side!=0).sum(),positive_years=positive,
                         ic=ic,low=lo,high=hi,**met))
        if deep:
            common.append(dict(model=name,**metrics(select(d,np.where(d.lstm_L.notna(),side,0)),days)))
        for scen,tag in [('slow','5sec'),('short','15min'),('long','60min')]:
            stress.append(dict(model=name,case=tag,**metrics(select(d,side,scenario=scen),days)))
        for tag,change in [('fees0',3),('double_fee',-3),('double_spread',-frame.spread)]:
            stress.append(dict(model=name,case=tag,**metrics(frame.assign(bp=frame.bp+change),days)))
    full=pd.DataFrame(full).set_index('model')
    st=pd.DataFrame(stress)
    full['pass_gate']=((full.closed>=300)&(full.positive_years>=4)&(full.pf>=1.2)&(full.low>0)&(full.unknown==0)&
        (st[st.case=='double_fee'].set_index('model').net_bp>0))
    full.to_csv(dest/'results.csv')
    st.to_csv(dest/'stress.csv',index=False)
    pd.DataFrame(by).to_csv(dest/'segments.csv',index=False)
    pd.DataFrame(annual).to_csv(dest/'annual.csv',index=False)
    pd.DataFrame(common).to_csv(dest/'common.csv',index=False)
    pnl=pd.DataFrame(monthly).pivot(index='month',columns='model',values='net_bp')
    pnl.to_csv(dest/'monthly.csv')
    pd.concat(logs,ignore_index=True).to_parquet(dest/'trades.parquet',index=False)
    factor=[]
    for year in sorted(set(days.year)):
        for item in json.loads((P/f'factors_{year}.json').read_text()):
            if item['selected']:factor.append(dict(year=year,factor=' '.join(item['spec']),avg=item['avg'],sd=item['sd'],test_ic=item['future_ic']))
    pd.DataFrame(factor).to_csv(dest/'factor_stability.csv',index=False)
    print(full[['forecasts','closed','unknown','net_bp','pf','sharpe','pass_gate']].round(3).to_string())
if __name__=='__main__':evaluate(*sys.argv[1:])

