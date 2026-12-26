from evaluate import *
def run():
    guard()
    z=pd.read_parquet(R/'opportunities.parquet')
    d=pd.read_parquet(R/'outcomes.parquet')
    grid=checked(ROOT/'r7_run/grid.parquet','5bcd0e4bbac2fe81eb5eaaa8cd279803d8cf3ffe43902e3ee3727856d63da192')
    late=checked(ROOT/'mechanism_run/delay.parquet','738dd4bd034c18cdd876fa26424e0d2cb7038451eda909bd40a24f8d9eae9e1f')
    for h in [0,30,300,900,1800,3600,7200,14400]:
        old=(late if h==30 else grid).loc[z.index if h==30 else z.index+pd.Timedelta(seconds=h)]
        assert np.allclose(old.values,z[[name+str(h) for name in 'tba']].values,equal_nan=True)
    print('price and time checks against prior independent quote grids',len(z)*8)
    for m in ['2016-02','2019-07','2022-09','2025-11']:
        table=pq.read_table(ROOT/'ticks/development'/f'{m}.parquet',columns=['timestamp','bid','ask'],use_threads=False).to_pandas()
        v=table.drop_duplicates('timestamp').set_index('timestamp').sort_index()
        for w in z.loc[m].sample(n=30,random_state=55).itertuples():
            end=w.Index
            a=v.loc[end-pd.Timedelta(seconds=60):end-pd.Timedelta(milliseconds=1)]
            change=((a.ask+a.bid)/2).diff().dropna()
            up=(change>0).sum();down=(change<0).sum()
            assert len(a)==w.n60 and up+down==w.m60 and np.isclose((up-down)/max(up+down,1),w.ti60)
        del table,v
    print('independent 60s pressure samples checked: 120')
    assets,meta=sources()
    p=gold()
    for date in ['2017-09-11 09:00:01','2020-04-28 10:30:01','2023-09-07 13:45:01','2025-07-15 12:15:01']:
        end=pd.Timestamp(date,tz='UTC')
        truncated=cross(p.loc[:end],{k:v.loc[:end-pd.Timedelta(minutes=10,seconds=1)] for k,v in assets.items()})
        ix=z.loc[:end].tail(50).index
        assert np.allclose(truncated.loc[ix].values,z.loc[ix,truncated.columns].values,equal_nan=True)
    print('4 truncated data checks; sources through 2025 only')
    res=pd.read_csv(R/'results.csv',index_col='book')
    for k,g in d.groupby('book'):
        assert g.index.year.max()<=2025 and g.index.normalize().is_unique
        if k in PRIMARY:
            parent=k[0]
            sel=first(z[z[parent].abs()==1])
            if len(k)>1:sel=sel[sel.valid&(sel[parent]*sel.ti60>0)]
            assert sel.index.equals(g.index) and np.array_equal(sel[parent],g.side)
            pair0=g.dropna(subset=['control'])
            c=z.loc[pair0.control]
            assert (c[parent]==0).all() and c.index.normalize().is_unique
            assert np.array_equal(bucket(c.index),bucket(pair0.index))
            assert (c.index.normalize()!=pair0.index.normalize()).all()
            if len(k)>1:assert c.valid.all() and (c.ti60.values*pair0.side.values>0).all()
            for field,eps,factor in [('vol',0,2),('move',1,3),('spread0',.1,3)]:
                ratio=(c[field].abs().values+eps)/(pair0[field].abs().values+eps)
                assert ratio.min()>=1/factor and ratio.max()<=factor
        for h in H:
            for u,prefix,ix in [(g,'p',g.index),(g[g.control.notna()],'c',pd.DatetimeIndex(g.control.dropna()))]:
                if len(ix)==0:continue
                due=ix.as_unit('ms').asi8+1000*h
                xx=z.loc[ix]
                start=xx.t0.values;finish=xx['t'+str(h)].values
                ok=(start<due)&np.isfinite(finish)
                assert np.array_equal(ok,u[prefix+str(h)].notna())
                assert (finish[ok]>due[ok]).all() and (finish[ok]<=due[ok]+60000).all()
                assert (start[ok]<finish[ok]).all()
                mid=xx.a0+xx.b0
                value=((xx['a'+str(h)]+xx['b'+str(h)]-mid)*u.side.values-(xx.a0-xx.b0+xx['a'+str(h)]-xx['b'+str(h)]))*10000/mid-3
                assert np.allclose(value.values[ok],u[prefix+str(h)].values[ok])
        assert np.isclose(g.net.sum(),res.at[k,'total'])
    print('all',len(d),'book rows, eligibility, matches, nine endpoints and totals verified')
    old=pd.read_parquet(ROOT/'mechanism_run/execution.parquet')
    ref=old[(old.key=='X')&(old.hours==2)].net
    assert ref.index.equals(d[d.book=='X'].index) and np.allclose(ref,d[d.book=='X'].net)
    print('silver original replay equivalent',len(ref))
    guard()
    print('storage event check passed')
if __name__=='__main__':run()
