from .mech_eval import *
def audit():
    b,s=inputs()
    z=pd.read_parquet(R/'signals.parquet')
    for stamp in ['2017-07-21 13:45:01','2020-03-19 09:30:01','2023-11-06 14:45:01','2025-06-12 08:15:01']:
        end=pd.Timestamp(stamp,tz='UTC')
        v=features(b.loc[:end],s.loc[:end-pd.Timedelta(minutes=10)])
        pd.testing.assert_frame_equal(v.tail(160),z.loc[:end,v.columns].tail(160),check_freq=False)
    print('Four prefix checks passed')
    g=pd.read_parquet(ROOT/'r7_run/grid.parquet')
    late=pd.read_parquet(R/'delay.parquet')
    d=pd.read_parquet(R/'execution.parquet')
    r=pd.read_csv(R/'results.csv')
    for (key,h),u in d.groupby(['key','hours']):
        development(u.index)
        assert u.index.normalize().is_unique
        all_events=z[z[key].abs()==1]
        idx=all_events.groupby(all_events.index.normalize()).head(1).index
        if h==8:idx=idx[idx.hour*60+idx.minute<=660]
        assert u.index.equals(idx) and np.array_equal(u.side,z.loc[idx,key])
        ctrl=u.dropna(subset=['control'])
        ti=pd.DatetimeIndex(ctrl.control)
        assert ti.normalize().is_unique and (ti.normalize()!=ctrl.index.normalize()).all()
        for part in ['year','quarter','hour','minute']:assert np.array_equal(getattr(ti,part),getattr(ctrl.index,part))
        assert (z.loc[ti,key]==0).all() and (ctrl.vol/ctrl.control_vol).between(2/3-1e-8,1.50000001).all()
        for f,p,i,src in [(u,'',idx,g),(u,'delay_',idx,late),(ctrl,'control_',ti,g)]:
            j=i+pd.Timedelta(hours=h)
            assert j.normalize().equals(i.normalize())
            a=src.loc[i];e=g.loc[j]
            v=(f.side==1).values
            ent=np.where(v,a.ask,a.bid)
            ext=np.where(v,e.bid,e.ask)
            val=(ext-ent)*f.side*20000/(a.ask.values+a.bid.values)-3
            assert np.allclose(f[p+'net'],val,equal_nan=True)
            assert np.array_equal(f[p+'net'].notna(),f[p+'status']==0)
            dt=f[p+'entry'].values-i.as_unit('ms').asi8-(30000 if p else 0)*(p=='delay_')
            wait=f[p+'exit'].values-j.as_unit('ms').asi8
            for t in [dt,wait]:assert (np.isnan(t)|((t>0)&(t<=60000))).all()
        m=r[(r.key==key)&(r.h==h)].iloc[0]
        assert np.isclose(m.total,u.net.sum()) and np.isclose(m.net,u.net.mean())
        assert np.allclose(u.net+u.opposite,-2*(u.spread+3),equal_nan=True)
    print('Verified',len(d),'event records including horizon duplicates;',len(r),'groups, controls, timing, prices, directions, totals')
    print('Primary',len(d[d.hours==2]),'closed',d[d.hours==2].net.count())
    print('No model fitting. Latest observed exit',pd.Timestamp(d.exit.max(),unit='ms',tz='UTC'))
def extra():
    d=pd.read_parquet(R/'execution.parquet')
    # For paired differences, resample the entire common calendar quarter as a unit.
    ids=np.random.default_rng(271).integers(0,40,(20000,40))
    def ci(v):
        q=v.index.year*4+v.index.quarter
        z=v.groupby(q).agg(['count','sum']).reindex(range(8065,8105),fill_value=0)
        assert z['count'].sum()==v.count()
        obs=z.to_numpy()[ids].sum(axis=1)
        return np.quantile(obs[:,1]/obs[:,0],[.025/8,1-.025/8])
    rows=[];diag=[]
    for key,h,reverse in [(key,2,False) for key in K]+[('L',8,False),('Q',4,True)]:
        f=d[(d.hours==h)&(d.key==key)]
        t=f.dropna(subset=['diff'])
        v=t.gross.abs()-t.control_gross.abs()
        net=f.opposite if reverse else f.net
        gain=t.opposite-(-t.control_gross-t.control_spread-3) if reverse else t['diff']
        name=key+str(h)+('rev' if reverse else '')
        yr=net.groupby(net.index.year).sum()
        lo,hi=ci(v);l1,h1=ci(gain);l2,h2=ci(net.dropna())
        count=(v.groupby(v.index.year).mean()>0).sum()
        rows.append(dict(name=name,n=len(t),event=t.gross.abs().mean(),control=t.control_gross.abs().mean(),
             vol_diff=v.mean(),vlo=lo,vhi=hi,vol_years=count,year_pos=(yr>0).sum(),net=net.mean(),lo=l2,hi=h2,
             diff=gain.mean(),dl=l1,dh=h1,no_best=(net.sum()-yr.max()),total=net.sum()))
        for field,group in [('year',t.index.year),('state',t.state)]:
            for lab,u in t.groupby(group):
                diag.append(dict(name=name,field=field,value=lab,n=len(u),vol_diff=v.loc[u.index].mean(),net_diff=gain.loc[u.index].mean()))
    pd.DataFrame(rows).to_csv(R/'diagnosis.csv',index=False)
    pd.DataFrame(diag).to_csv(R/'paired_segments.csv',index=False)
    print(pd.DataFrame(rows).round(2).to_string(index=False))
if __name__=='__main__':audit();extra()

