"""Second replay from development tick files, plus calendar, prefix and ML checks."""
import pandas as pd,numpy as np,joblib
from .r6execute import R,MONTHS,HOR,read
from .r6signals import signals,loadbars,calendar,blackouts,NAMES,ROOT,digest
from .r6ml import features,BOOKS,matured,ms
def verify():
    b=loadbars(5);t=loadbars(15)
    full,_=signals(b,t)
    for day in ('2018-11-14 15:30','2021-03-11 13:50','2024-09-05 16:30','2025-01-16 06:35'):
        end=pd.Timestamp(day,tz='UTC')+pd.Timedelta(seconds=1)
        # Compare actionable signals at a prefix boundary with the same rows produced in batch.
        sub,_=signals(b.loc[:end],t.loc[:end])
        pd.testing.assert_frame_equal(sub.tail(20),full.loc[:end].tail(20),check_freq=False)
    del b,t,sub,full
    f=pd.read_parquet(R/'execution.parquet')
    time=pd.read_parquet(R/'trend.parquet')
    ti=time.index.as_unit('ms').asi8
    vals=time.direction.values
    for name,g in f.groupby('book'):
        ts=g.index.as_unit('ms').asi8
        assert g.index.is_unique and (np.diff(ts)>(g.window.values[:-1]+1)*60000).all()
        if name in ['S8','A','B','S8_full']:
            for window,v in g.groupby('window'):assert not blackouts(v.index,window,calendar()).any()
    print('prefix, spacing and calendar checks passed',flush=True)
    rows=[]
    current=read(0)
    manifest=pd.read_csv(ROOT/'R1_QA/train_2016_2025.csv')
    for k,m in enumerate(MONTHS):
        assert digest(ROOT/'ticks/development'/f'{m}.parquet')==manifest.sha256[k]
        following=read(k+1) if k<119 else None
        if following:
            n=following[0].searchsorted((m+1).start_time.value//10**6+107*60000,'right')
            current=tuple(np.concatenate([u,v[:n]]) for u,v in zip(current,following))
        tick,bid,ask=current
        edges=np.flatnonzero(np.diff(tick)>120000)+1
        z=f[(f.index.year==m.year)&(f.index.month==m.month)]
        for w in z.itertuples():
            d=ms(w.Index);s=w.side
            i=np.searchsorted(tick,d,side='right')
            if i==len(tick) or tick[i]>d+60000:
                assert w.status==1;continue
            entry=ask if s==1 else bid
            exit_=bid if s==1 else ask
            first=i
            if w.limit_order:
                expiry=d+2700000
                ix=ti.searchsorted(d,'right')
                while ix<len(ti) and ti[ix]<expiry:
                    if vals[ix]!=s:expiry=ti[ix];break
                    ix+=1
                stop=tick.searchsorted(expiry)
                limit=entry[i:stop]<=w.limit*1000 if s==1 else entry[i:stop]>=w.limit*1000
                gap=np.flatnonzero(np.diff(tick[i:stop])>120000)
                if not limit.any() or (len(gap) and gap[0]<limit.argmax()):
                    assert w.status in (1,4);continue
                i+=limit.argmax()
                if (bid[i]-1000*w.guard)*s<0:
                    assert w.status==1;continue
            due=int(tick[i] if w.limit_order else d)+60000*w.hold
            j=tick.searchsorted(due,'right')
            if w.book not in HOR:
                if w.status in (2,3):
                    assert j>=len(tick) or tick[j]-due>60000 or (np.diff(tick[i:j+1])>60000).any()
                    continue
                moves=(exit_[i+1:j].astype(float)-entry[i])*s
                profit=2000*w.atr if w.book.endswith('_atr') else 5000
                loss=1500*w.atr if w.book.endswith('_atr') else 5000
                test=(moves>=profit)|(moves<=-loss)
                if test.any():
                    u=test.argmax()
                    assert w.reason==('tp' if moves[u]>0 else 'sl')
                    due=tick[i+1+u];j=tick.searchsorted(due,'right')
                else:assert w.reason=='time'
                assert edges.searchsorted(j,'right')==edges.searchsorted(i,'right')
            if j>=len(tick) or tick[j]-due>60000:
                assert w.status==2;continue
            assert w.status==0 and i>=first and tick[i]==w.entry and tick[j]==w.exit
            mid=(float(ask[i])+bid[i])/2
            bp=(float(exit_[j])-entry[i])*s*1e4/mid-3
            assert abs(bp-w.bp)<1e-8 and w.entry>d and w.exit<=d+(w.window+1)*60000
            rows.append((w.book,w.Index,(float(ask[j])+bid[j]-ask[i]-bid[i])*s*5000/mid,
                (float(ask[i])-bid[i]+ask[j]-bid[j])*5000/mid,(exit_[j]-entry[i])*s/1000.,(w.exit-w.entry)/60000.))
        current=following
    u=pd.DataFrame(rows,columns=['book','decision','gross_bp','spread_bp','dollars','minutes'])
    assert len(u)==(f.status==0).sum()
    u.to_parquet(R/'checked_fills.parquet',index=False)
    u[u.decision.dt.year>=2021].groupby('book')[['gross_bp','spread_bp','dollars','minutes']].mean().to_csv(R/'economics.csv')
    print('all raw orders',len(f),'checked fills',len(rows),flush=True)
def filters():
    f=pd.read_parquet(R/'execution.parquet')
    x=pd.read_parquet(ROOT/'r5_run/features.parquet')
    pred=pd.read_parquet(R/'forecasts.parquet')
    sub=pd.read_parquet(R/'filtered.parquet')
    folds=pd.read_csv(R/'folds.csv')
    for k in BOOKS:
        g=f[f.book==k]
        a=features(g,x)
        obj,cols,cuts=joblib.load(R/f'{k}.joblib')
        assert cols==list(a) and np.isfinite(obj.predict(a.values[-50:])).all()
        h=pred[pred.book==k]
        for r in folds[folds.book==k].itertuples():
            date=pd.Timestamp(r.cutoff)
            assert r.latest<ms(date) and r.train==matured(g,date).sum()
            v=h[(h.index>=date)&(h.index<date+pd.DateOffset(months=3))]
            assert len(v)==r.valid
            if 2021<=date.year<2026:
                for key in ['positive','half','quarter','adaptive']:
                    assert np.array_equal(v.forecast>getattr(r,key),v[key])
        for key in ['positive','half','quarter','adaptive']:
            z=sub[sub.book==k+'_'+key]
            assert h.index[h[key]].equals(z.index)
            assert np.allclose(z.bp,g.loc[z.index,'bp'],equal_nan=True)
    for tag,data in [('base',f[f.index.year>=2021]),('ml',sub)]:
        mon=pd.read_csv(R/f'{tag}_monthly.csv',index_col=0)
        for name in mon:
            g=data[data.book==name]
            assert np.allclose(mon[name],g.groupby(g.index.strftime('%Y-%m')).bp.sum().reindex(mon.index,fill_value=0))
    print('verified',len(folds),'folds including archives',len(sub),'selected orders',flush=True)
if __name__=='__main__':verify();filters()
