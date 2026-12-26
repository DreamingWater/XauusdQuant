from evaluate import *
def verify():
    guard()
    a=pd.read_parquet(R/'trades.parquet')
    assert a.groupby(['book',a.index.date]).size().max()==1
    q=pd.read_csv(R/'summary.csv').set_index('book')
    for k,row in q.iterrows():
        v=a[a.book==k]
        assert v.net.count()==row.n and np.isclose(v.net.mean(),row.net)
        assert np.isclose(v.net.sum(),row.total)
        assert v['first'].all()
    records=[]
    bars0=pd.read_parquet(ROOT/'bars_checked/train_2016_2025/M5.parquet').set_index('available_utc')
    bars1=pd.read_parquet(ROOT/'bars_checked/train_2016_2025/M15.parquet').set_index('available_utc')
    for m in ['2016-02','2018-07','2020-04','2023-09','2025-11']:
        guard()
        u=a[a.index.strftime('%Y-%m')==m]
        def get(fn):
            w=pd.read_parquet(fn,columns=['timestamp','bid','ask'],use_threads=False)
            return w.drop_duplicates('timestamp').set_index('timestamp')
        g=get(ROOT/f'ticks/development/{m}.parquet')
        s=get(R/f'raw/{m}.parquet')
        def before(d,tm):
            p=d.index.searchsorted(tm)-1
            assert 0<(tm-d.index[p]).total_seconds()<=2
            return d.iloc[p]
        for tm,v in u.iterrows():
            k=v.book
            h=60 if k in 'SL' else 7200
            if k in 'SL':
                old=tm-pd.Timedelta(seconds=10)
                change=(before(s,tm)/before(s,old)-1)*10000
                assert np.isclose(change.bid,v.db) and np.isclose(change.ask,v.da)
                assert np.isclose((before(g,tm).sum()/before(g,old).sum()-1)*10000,v.move)
                if k=='L':
                    last=bars0.loc[:tm].tail(12)
                    loc=(before(g,tm).bid/1000-last.bid_low.min())/(last.bid_high.max()-last.bid_low.min())
                    assert np.isclose(loc,v['loc']) and (loc-.5)*v.sign<=-.25
            else:
                b=bars0.loc[:tm].tail(49)
                p=b.iloc[:-1];cur=b.iloc[-1]
                assert len(p)==48 and p.full_minutes.all() and cur.name==tm
                if k in 'FW':
                    assert (cur.bid_low<p.tail(12).bid_low.min()<cur.bid_close if v.sign==1 else cur.bid_high>p.tail(12).bid_high.max()>cur.bid_close)
                if k in 'BCK':
                    prev=p if k=='K' else p.tail(12)
                    assert cur.bid_close>prev.bid_high.max() if v.sign==1 else cur.bid_close<prev.bid_low.min()
                if k=='P':
                    ref=bars1.loc[:tm-pd.Timedelta(minutes=5)].iloc[-1]
                    mid=(ref.bid_open+ref.bid_close)/2
                    assert cur.bid_low<=mid<cur.bid_close if v.sign==1 else cur.bid_high>=mid>cur.bid_close
            for name,lag in [('in',1),('slow',3)]+[('x'+str(j),j) for j in H]:
                d=tm+pd.Timedelta(seconds=lag)
                i=g.index.searchsorted(d,side='right')
                if i==len(g) or g.index[i]>d+pd.Timedelta(seconds=10):
                    assert pd.isna(v[name+'t'])
                else:
                    assert g.index[i].value//1000000==v[name+'t']
                    assert g.bid.iat[i]==v[name+'b'] and g.ask.iat[i]==v[name+'a']
        print(m,len(u))
        records.append(dict(month=m,trades=len(u),quotes=10*len(u),cross=u.book.isin(['S','L']).sum()))
        del g,s
        time.sleep(.4)
    pd.DataFrame(records).to_csv(R/'verification.csv',index=False)
    guard()
if __name__=='__main__':verify()
