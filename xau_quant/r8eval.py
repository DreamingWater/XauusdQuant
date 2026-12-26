from .r8study import *
from .r1risk import metrics,bootstrap
KEYS=['Long','Rule','Gold','Dollar','Full','Lag','NoBuffer','LongGate']
def month(x):
    return x.groupby(x.index.strftime('%Y-%m')).sum().reindex(pd.period_range('2021-01','2025-12',freq='M').astype(str),fill_value=0.)
def account(t,side):
    w=t[side!=0].copy()
    w['side']=side
    w['carry']=financing(w.bill,w.days,w.side)
    w['bp']=w.gross*w.side-w.spread-3-w.carry
    w['benchmark']=w.gross-w.spread-3-financing(w.bill,w.days,1)
    return w
def measure(w,ref):
    b=metrics(w.rename_axis('decision').reset_index(),pd.date_range('2021-01-01','2025-12-31',tz='UTC'))
    b.pop('sharpe')
    z=w[w.status==0]
    m=month(z.bp)
    yrs=m.groupby(m.index.str[:4]).sum()
    lo,hi=bootstrap(m)
    d=z.bp-z.benchmark
    dl,dh=bootstrap(month(d))
    # Matched-frequency control in same quarter and time slot.
    c=ref[ref.status==0]
    bins=c.index.year*1000+c.index.quarter*100+c.index.hour
    matched=c.bp.groupby(bins).transform('mean').reindex(z.index)
    assert matched.notna().all()
    rl,rh=bootstrap(month(z.bp-matched))
    n=len(z);net=z.bp.sum()
    return dict(**b,positive=(yrs>0).sum(),low=lo,high=hi,no_extra=net+3*n,double=net-3*n,
           no_best=net-yrs.max(),no_top5=net-z.bp.nlargest(5).sum(),gross=(z.gross*z.side).mean(),spread=z.spread.mean(),
           carry=z.carry.mean(),flat2=(z.bp+z.carry-2*z.days).sum(),flat5=(z.bp+z.carry-5*z.days).sum(),
           same=z.benchmark.sum(),lift=d.sum(),lift_low=dl,lift_high=dh,matched=matched.sum(),match_low=rl,match_high=rh,
           delayed=(z.delay>0).sum(),max_h=((z.exit-z.entry)/36e5).max())
def run():
    data=pd.read_parquet(R/'predictions.parquet')
    out={};monthly={};trades=[];reg=[]
    for h,t in data.groupby('hours'):
        for label,v in [(str(h),t)]+([('8a',t[t.index.hour==2])] if h==8 else []):
            ref=account(v,v.Long)
            for key in KEYS:
                name=key+'_'+label
                w=account(v,v[key])
                st=measure(w,ref)
                base=out.get('Long_'+label,st)
                st['gain']=st['net_bp']-base['net_bp']
                st['dd_saved']=base['drawdown_bp']-st['drawdown_bp']
                st['passed']=st['closed']>=300 and st['positive']>=4 and st['pf']>=1.2 and st['low']>0 and st['double']>0 and st['unknown']==0 and st['gain']>0 and st['dd_saved']>0
                out[name]=st;monthly[name]=month(w.bp)
                trades.append(w.assign(book=name))
                if key in ('Full','Long'):
                    for phase,u in v.groupby('state'):
                        z=w[w.state==phase]
                        reg.append(dict(book=name,state=phase,opportunities=len(u),filled=z.bp.count(),net=z.bp.sum(),mean=z.bp.mean(),unknown=(z.status>1).sum(),longs=((z.status==0)&(z.side>0)).sum()))
    df=pd.DataFrame(out).T.infer_objects()
    df.to_csv(R/'results.csv')
    pd.DataFrame(reg).to_csv(R/'states.csv',index=False)
    a=pd.DataFrame(monthly)
    a.to_csv(R/'monthly.csv')
    a.groupby(a.index.str[:4]).sum().T.to_csv(R/'annual.csv')
    pd.concat(trades).to_parquet(R/'trades.parquet')
    data[data.status>1].to_csv(R/'exceptions.csv')
    print(df.query('passed').index.tolist())
    print(df.loc[df.index.str.startswith(('Long_','Full_'))|df.net_bp.gt(0),['closed','unknown','net_bp','mean_bp','drawdown_bp','pf','positive','lift','matched','low']].round(2).to_string())
if __name__=='__main__':run()
