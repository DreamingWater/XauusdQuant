from .r8study import *
from .r4data import read,MONTHS
def replay():
    t=pd.read_parquet(R/'clock.parquet')
    manifest=pd.read_csv(ROOT/'R1_QA/train_2016_2025.csv')
    grid=pd.read_parquet(ROOT/'r7_run/grid.parquet')
    for n,m in enumerate(MONTHS):
        assert digest(ROOT/'ticks/development'/f'{m}.parquet')==manifest.sha256[n]
        tm,b,a=read(n)
        for key,ix,stamp,bid,ask in [('open',t.index,'entry','eb','ea'),('exit',pd.DatetimeIndex(t.fill_clock),'exit','xb','xa')]:
            mask=(ix.year==m.year)&(ix.month==m.month)
            v=t[mask]
            d=ix[mask].as_unit('ms').asi8
            i=tm.searchsorted(d+1)
            ok=tm.searchsorted(d+60000,'right')>i
            assert np.array_equal(ok,v[stamp].notna())
            assert np.array_equal(np.c_[tm[i[ok]],b[i[ok]],a[i[ok]]],v.loc[ok,[stamp,bid,ask]].to_numpy())
    for h,g in t.groupby('hours'):
        development(g.index)
        assert (g.index[1:]>pd.DatetimeIndex(g.fill_clock[:-1])+pd.Timedelta(minutes=1)).all()
        z=g[g.status==0]
        assert ((z.exit-z.entry)<120*36e5).all()
        if h<=8:
            dt=pd.DatetimeIndex(pd.to_datetime(z.exit,unit='ms',utc=True))
            assert (dt.normalize()==z.index.normalize()).all() and ((dt.tz_convert('America/New_York').tz_localize(None)-pd.Timedelta(hours=17)).normalize()==(z.index.tz_convert('America/New_York').tz_localize(None)-pd.Timedelta(hours=17)).normalize()).all()
        for row in g[(g.delay>0)|(g.status==2)].itertuples():
            end=(row.fill_clock-pd.Timedelta(minutes=5)) if row.status==0 else (row.Index.normalize()+pd.Timedelta('20h50min1s') if h<=8 else row.Index+pd.Timedelta('119h55min'))
            assert grid.loc[row.due:end,'when'].isna().all()
    print('120 development file hashes, all',len(t),'opportunities, retry gaps and holding limits passed')
if __name__=='__main__':replay()

