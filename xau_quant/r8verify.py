from .r8eval import *
def check():
    ref=pd.read_parquet(R/'clock.parquet')
    pred=pd.read_parquet(R/'predictions.parquet')
    folds=pd.read_csv(R/'folds.csv')
    x=pd.read_parquet(R/'features.parquet')
    slow=pd.read_parquet(R/'lagged.parquet')
    assert len(folds)==560
    for f in folds.itertuples():
        cut=pd.Timestamp(f.cut)
        g=ref[ref.hours==f.hours]
        valid=(slow if f.model=='Lag' else x).loc[g.index].notna().all(axis=1)
        ok=(g.status==0)&(g.exit<cut.value//1000000)&(g.due+pd.Timedelta(minutes=1)<cut)&valid
        assert f.n==ok.sum() and f.latest==g.exit[ok].max() and f.latest<cut.value//1000000
        assert f.valid==((g.index>=cut)&(g.index<cut+pd.DateOffset(months=3))&valid).sum()
    xx=x.drop(columns=['ready_real5','ready_dxy'])
    for h,t in pred.groupby('hours'):
        score=t[['estimate','amplitude','estspread']].values
        assert np.array_equal(t.Full,orders(t,score,.15))
        j=t.index>=pd.Timestamp('2025-10-01',tz='UTC')
        model=joblib.load(R/f'last_{h}.joblib')
        assert np.allclose(model.predict(xx.loc[t.index[j]]),score[j])
    tr=pd.read_parquet(R/'trades.parquet')
    res=pd.read_csv(R/'results.csv',index_col=0)
    assert np.allclose(pd.read_csv(R/'annual.csv',index_col=0).sum(axis=1),res.net_bp)
    grid=pd.read_parquet(ROOT/'r7_run/grid.parquet')
    tm=grid.when.dropna().values
    price=grid.dropna()[['bid','ask']].values
    rows=[]
    for name,g in tr.groupby('book'):
        z=g[g.status==0]
        assert np.isclose(z.bp.sum(),res.at[name,'net_bp'])
        if not name.startswith(('Full_','Long_','Rule_','Gold_','NoBuffer_')):continue
        equity=peak=dd=0.
        for w in z.itertuples():
            i,j=tm.searchsorted([w.entry,w.exit])
            P=price[i:j+1,0 if w.side==1 else 1]
            gross=(P-(w.ea if w.side==1 else w.eb))*w.side*20000/(w.ea+w.eb)
            carry=(tm[i:j+1]//86400000-w.entry//86400000)*(2+w.side*w.bill)*100/365
            path=equity+gross-3-carry
            assert abs(path[-1]-equity-w.bp)<1e-7
            dd=max(dd,(np.maximum.accumulate(np.maximum(peak,path))-path).max())
            peak=max(peak,path.max());equity=path[-1]
        assert dd+1e-6>=res.at[name,'drawdown_bp']
        rows.append(dict(book=name,mark_dd=dd))
    pd.DataFrame(rows).to_csv(R/'mark.csv',index=False)
    print('560 training boundaries, 7 model reloads, full risk decisions, all annual totals, mark-to-market exits checked')
if __name__=='__main__':check()

