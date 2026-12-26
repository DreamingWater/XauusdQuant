"""Post-hoc robustness tests. Do not feed these choices to the prespecified portfolio."""
from .r7study import *
def retry(grid):
    # Five-minute retries, starting at the due decision. Only change exit, not initial signal.
    orig=pd.read_csv(R/'daily_signals.csv',index_col=0)
    orig.index=pd.to_datetime(orig.index,utc=True)
    assert orig.equals(factors(loadbars(5).c.reindex(orig.index)))
    for j in [210,1100,1675,2290]:
        p=loadbars(5).c.reindex(orig.index[:j])
        pd.testing.assert_frame_equal(factors(p),orig.iloc[:j],check_freq=False)
    valid=grid.dropna()
    results=[];rows=[]
    for h in H:
        n=int(h[:-1]);ix=orig.index
        due=ix+pd.Timedelta(hours=n) if h.endswith('h') else ix+pd.offsets.BDay(n)-pd.Timedelta(minutes=5)
        # Retry for up to 96 hours without consulting any later date to choose orders.
        pos=valid.index.get_indexer(due,method='backfill',tolerance=pd.Timedelta(days=4))
        alt=due.where(pos<0,valid.index.take(pos))
        g=grid.loc[ix].rename(columns={'when':'entry','bid':'eb','ask':'ea'})
        g['due']=alt
        g['days']=(alt.normalize()-ix.normalize()).days
        g['delay']=(alt-due).total_seconds()/60
        for k in F:
            shifts=range(-1,5) if h=='5d' and k in ('T5','L','U') else [-1]
            for shift in shifts:
                signal=orig[k]
                keep=(ix.year==due.year)&signal.ne(0)&((ix.weekday==shift) if shift>=0 else True)
                z=g[keep].copy()
                z['side']=signal.loc[keep]
                z=execute(z,grid)
                ids=[];busy=-1
                for j,w in enumerate(z.itertuples()):
                    if w.Index.value<=busy:continue
                    ids.append(j)
                    busy=(w.due+(pd.Timedelta(days=4) if w.status==2 else pd.Timedelta(minutes=1))).value
                t=z.iloc[ids]
                key=k+'_'+h+('' if shift<0 else '_'+str(shift))
                results.append(t.assign(book=key))
                for year in [2016,2021]:
                    st=summary(t,year,year+4)
                    late=t[(t.index.year>=year)&(t.index.year<=year+4)]
                    rows.append(dict(book=key,start=year,delayed=int((late.delay>0).sum()),**st))
    pd.concat(results).to_parquet(R/'retry.parquet')
    pd.DataFrame(rows).to_csv(R/'retry.csv',index=False)
def audit():
    x=pd.read_parquet(R/'orders.parquet')
    grid=pd.read_parquet(R/'grid.parquet')
    development(grid.index)
    retry(grid)
    late=pd.read_csv(R/'late.csv',index_col=0)
    annual=pd.read_csv(R/'annual.csv',index_col=0)
    assert np.allclose(annual.iloc[:,5:].sum(axis=1),late.net_bp)
    base=pd.read_csv(ROOT/'r6_run/base_results.csv',index_col=0)
    for k in ['A','B','S8']:
        for field in ['closed','unknown','net_bp','drawdown_bp','pf']:
            assert np.isclose(late.at[k+'_all',field],base.at[k,field])
    for file in ['orders','retry']:
        v=pd.read_parquet(R/(file+'.parquet'))
        for k,g in v.groupby('book'):
            development(g.index)
            assert g.index.is_unique
            if not g.due.notna().all() or 'paired' in k:continue
            assert (g.index[1:]>pd.DatetimeIndex(g.due.iloc[:-1])+pd.Timedelta(minutes=1)).all()
            z=g[g.status==0]
            assert (z.entry>z.index.as_unit('ms').asi8).all()
            assert (z.exit>z.entry).all()
            assert (z.exit<pd.Timestamp('2026-01-01',tz='UTC').value//10**6).all()
            assert np.array_equal(z.exit,grid.loc[z.due,'when'])
            raw=np.where(z.side==1,z.xb-z.ea,z.eb-z.xa)
            assert np.allclose(z.bp,raw*20000/(z.ea+z.eb)-3-2*z.days)
        print(file,len(v),'records verified',flush=True)
    pairs=[];screens=[]
    x=x[x.index.year>=2021]
    for k in ['A','B','S8']:
        for suffix in ['all','four']:
            u=x[x.book==k+'_paired_'+suffix]
            v=x[x.book==k+'_4h_'+suffix]
            assert u.index.equals(v.index) and u.entry.equals(v.entry)
            m=(u.status==0)&(v.status==0)
            diff=v.bp[m]-u.bp[m]
            lo,hi=bootstrap(diff.groupby(diff.index.strftime('%Y-%m')).sum().reindex(pd.period_range('2021-01','2025-12',freq='M').astype(str),fill_value=0))
            pairs.append(dict(book=k+'_'+suffix,closed=m.sum(),unpaired=len(u)-m.sum(),old=u.bp[m].mean(),new=v.bp[m].mean(),delta=diff.mean(),low=lo/m.sum(),high=hi/m.sum()))
        if k=='S8':continue
        ref=x[x.book==k+'_all']
        for label in late.index:
            if not label.startswith(k+'_') or label+'_reject' not in late.index:continue
            kept=x[x.book==label];lost=x[x.book==label+'_reject']
            assert len(kept)+len(lost)==len(ref) and not len(lost.index.intersection(kept.index))
            assert np.isclose(kept.bp.sum()+lost.bp.sum(),ref.bp.sum())
            z=kept.bp.dropna()
            win=z[z>0].mean();loss=-z[z<0].mean()
            screens.append(dict(book=label,n=len(z),retained=len(z)/ref.bp.count(),kept=z.mean(),rejected=lost.bp.mean(),win_pct=100*(z>0).mean(),break_pct=100*loss/(loss+win)))
    pd.DataFrame(pairs).to_csv(R/'pairs.csv',index=False)
    pd.DataFrame(screens).to_csv(R/'screens.csv',index=False)
    print('prefix, R6 reconciliation, pairs, screening partitions and totals passed')
if __name__=='__main__':audit()
