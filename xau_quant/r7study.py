import numpy as np,pandas as pd
from .r7inputs import R,ROOT,old,development
from .r6signals import loadbars,blackouts,calendar
from .r6execute import lock,quarantine
from .r4data import allowed
from .r1risk import bootstrap,metrics
H=['1h','4h','8h','12h','1d','3d','5d']
F=['L','T5','T20','C','X','R','P','U']
def factors(p):
    r=p.pct_change(fill_method=None)
    v=r.shift().rolling(20,min_periods=18).std()
    t=np.sign(p-p.shift(20))
    s=np.sign(p-p.shift(5))
    prior=p.shift().rolling(20,min_periods=18)
    x=(p>prior.max()).astype(int)-(p<prior.min()).astype(int)
    return pd.DataFrame(dict(L=1,T5=s,T20=t,C=t.where(t==s),X=x,R=-np.sign(r).where(r.abs()>v),
                             P=t.where(r*t<0),U=t.where(t>0)),index=p.index).where(
                             (prior.count()>=18)&p.notna(),axis=0).fillna(0).astype(int)
def execute(g,grid):
    q=grid.reindex(g.due).set_axis(g.index)
    g['exit']=q.when
    g['xb']=q.bid;g['xa']=q.ask
    g['status']=np.select([g.entry.isna()|g.entry.eq(0),q.when.isna()],[1,2],0)
    mid=(g.ea+g.eb)/2
    g['gross']=((g.xa+g.xb)/2-mid)*g.side*10000/mid
    g['spread']=(g.xa-g.xb+g.ea-g.eb)*5000/mid
    g['bp']=g.gross-g.spread-3-g.days*2
    return g
def daily(b,grid):
    ix=pd.bdate_range('2016-01-01','2025-12-31',tz='UTC')+pd.Timedelta('7h5min1s')
    p=b.c.reindex(ix)
    signals=factors(p)
    signals.to_csv(R/'daily_signals.csv')
    frames=[]
    for h in H:
        n=int(h[:-1])
        due=ix+pd.Timedelta(hours=n) if h.endswith('h') else ix+pd.offsets.BDay(n)-pd.Timedelta(minutes=5)
        z=grid.loc[ix].rename(columns={'when':'entry','bid':'eb','ask':'ea'})
        z['due']=due
        z['days']=(due.normalize()-ix.normalize()).days
        for k in F:
            m=(signals[k]!=0)&(due.year==ix.year)
            g=z[m].copy()
            g['side']=signals.loc[m,k]
            g=execute(g,grid)
            busy=-1;keep=[]
            for j,w in enumerate(g.itertuples()):
                if w.Index.value<=busy:continue
                keep.append(j)
                busy=(w.due.normalize()+pd.Timedelta(days=1) if w.status>=2 else w.due+pd.Timedelta(minutes=1)).value
            frames.append(g.iloc[keep].assign(book=k+'_'+h))
    return pd.concat(frames)
def screens(g,s,b,t):
    i=g.index;side=g.side
    def lag(x,n):return x.reindex(i-pd.Timedelta(minutes=n)).set_axis(i)
    def at(x):return x.reindex(i)
    h=at(t.h);l=at(t.l);c=at(t.c)
    recent=pd.concat([lag(s.A,k) for k in [15,30,45,60]],axis=1)
    a=pd.DataFrame(dict(direction=(c-lag(t.c,60))*side>0,
            close_edge=np.where(side>0,h-c,c-l)<=(h-l)*.25,
            impulse=(c-at(t.o)).abs()>=1.2*at(t.atr),
            fresh=recent.notna().all(axis=1)&~recent.eq(side,axis=0).any(axis=1)),index=i)
    hh=pd.concat([lag(b.h,k*5) for k in range(1,25)],axis=1)
    ll=pd.concat([lag(b.l,k*5) for k in range(1,25)],axis=1)
    high=hh.max(axis=1);low=ll.min(axis=1)
    tol=.25*g.atr
    touches=(hh.ge(high-tol,axis=0).sum(axis=1)>=2)&(ll.le(low+tol,axis=0).sum(axis=1)>=2)
    wick=np.where(side>0,np.minimum(at(b.o),at(b.c))-at(b.l),at(b.h)-np.maximum(at(b.o),at(b.c)))
    box=pd.DataFrame(dict(touches=touches,flat=(g.price-lag(b.c,120)).abs()<.3*(high-low),
                          wick=wick>=.4*(at(b.h)-at(b.l)),room=np.where(side>0,high-g.price,g.price-low)>=5+g.spread+.0003*g.price),index=i)
    a['cheap']=box['cheap']=g.spread/g.price<=.0002
    return a,box
def wool(b,grid):
    f=pd.read_parquet(R/'wool.parquet')
    s=old('signals');t=loadbars(15)
    fills=old('checked_fills')
    results=[];logs=[]
    for k in ['A','B','S8']:
        g=f[f.book==k].copy()
        y=fills[fills.book==k].set_index('decision')
        g['gross']=y.gross_bp;g['spread_bp']=y.spread_bp
        a,box=screens(g,s,b,t)
        tests=a if k=='A' else box
        score=a.sum(axis=1).where(g.branch=='A',box.sum(axis=1))
        g['score']=score
        g['days']=0
        g['spread']=g.spread_bp
        if k!='S8':
            logs.append(g[['book','branch','score','bp','side','status','reason']].join(tests))
            for label,mask in list(tests.items())+[('five',score==5),('four',score>=4)]:
                for flag in [True,False]:
                    results.append(g[mask==flag].assign(book=k+'_'+label+('' if flag else '_reject')))
        else:results.append(g[score>=4].assign(book=k+'_four'))
        results.append(g.assign(book=k+'_all'))
        ok=allowed(g.index,240)&~blackouts(g.index,240,calendar())
        z=g[ok].copy()
        z=z.iloc[lock(z.index,np.full(len(z),240))]
        z['due']=z.index+pd.Timedelta(hours=4)
        base=z.copy()
        ext=execute(z.copy(),grid)
        ext.loc[base.status==4,'status']=4
        for suffix,mask in [('all',base.score>=0),('four',base.score>=4)]:
            results.extend([base[mask].assign(book=k+'_paired_'+suffix),ext[mask].assign(book=k+'_4h_'+suffix)])
    pd.concat(logs).to_csv(R/'screen_log.csv')
    return pd.concat(results)
def summary(g,start,end):
    ix=pd.date_range(str(start),str(end+1),inclusive='left',tz='UTC')
    g=g[(g.index.year>=start)&(g.index.year<=end)]
    r=metrics(g.rename_axis('decision').reset_index(),ix)
    z=g[g.status==0]
    assert z.bp.notna().all() and g.bp.notna().sum()==len(z)
    pnl=z.bp.groupby(z.index.strftime('%Y-%m')).sum().reindex(ix.strftime('%Y-%m').unique(),fill_value=0.)
    lo,hi=bootstrap(pnl)
    years=pnl.groupby(pnl.index.str[:4]).sum()
    n=len(z);net=r['net_bp']
    dbl=net-3*n
    long=(z.gross*z.side-z.spread-3-z.days*2)
    rev=z.bp-2*z.gross
    gain=z.bp-long
    dl,dh=bootstrap(gain.groupby(z.index.strftime('%Y-%m')).sum().reindex(pnl.index,fill_value=0.))
    passed=n>=300 and (years>0).mean()>=.8 and r['pf']>=1.2 and lo>0 and dbl>0 and r['unknown']==0
    r.pop('sharpe')
    return dict(**r,gross=z.gross.mean(),spread=z.spread.mean(),carry=2*z.days.mean(),positive=(years>0).sum(),low=lo,high=hi,double=dbl,
                zero_carry=net+2*z.days.sum(),high_carry=net-3*z.days.sum(),break_even=(net/z.days.sum()+2 if z.days.sum() else np.nan),
                no_best=net-years.max(),no_top5=net-z.bp.nlargest(5).sum(),long_only=long.sum(),reverse=rev.sum(),
                lift=gain.sum(),lift_low=dl,lift_high=dh,passed=passed)
def evaluate(x,keys,start,end):
    return pd.DataFrame({k:summary(x[x.book==k],start,end) for k in keys}).T.infer_objects()
def run():
    grid=pd.read_parquet(R/'grid.parquet')
    development(grid.index)
    b=loadbars(5)
    d=daily(b,grid)
    w=wool(b,grid)
    print('prepared',len(d),len(w),flush=True)
    records=[];extra=[]
    for yr in range(2021,2026):
        tab=evaluate(d,d.book.unique(),2016,yr-1)
        tab['score']=tab.low/tab.closed
        tab=tab[~tab.index.str.startswith('L_')]
        for name,mask in [('Strict',tab.passed),('Loose',(tab.net_bp>0)&(tab.closed>=100)&(tab.unknown==0))]:
            eligible=tab[mask]
            best=eligible.score.idxmax() if len(eligible) else 'cash'
            records.append(dict(year=yr,policy=name,best=best,eligible=len(eligible),score=eligible.score.max()))
            extra.append(d[(d.index.year==yr)&(d.book==best)].assign(book=name))
        tab.to_csv(R/f'train{yr}.csv')
    pd.DataFrame(records).to_csv(R/'selection.csv',index=False)
    x=pd.concat([d,w,*extra])
    keys=list(d.book.unique())+list(w.book.unique())+['Strict','Loose']
    x.to_parquet(R/'orders.parquet')
    for label,start,end in [('early',2016,2020),('late',2021,2025),('full',2016,2025)]:
        table=evaluate(x,keys,start,end)
        if label=='early':early=table
        if label=='late':
            table['accepted']=table.passed&(early.net_bp>0)
            print('passes',table[table.accepted].index.tolist(),flush=True)
        table.to_csv(R/(label+'.csv'))
    x[x.status>=2].to_csv(R/'exceptions.csv')
    y=x.groupby(['book',x.index.year]).bp.sum().unstack().reindex(keys).fillna(0.)
    y.to_csv(R/'annual.csv')
    x.groupby(['book',x.index.strftime('%Y-%m')]).bp.sum().unstack().reindex(keys).fillna(0.).to_csv(R/'monthly.csv')
    print('done',len(keys))
if __name__=='__main__':run()

