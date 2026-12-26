from evaluate import *
def run():
    guard()
    z=pd.read_parquet(R/'opportunities.parquet')
    out=pd.read_parquet(R/'outcomes.parquet')
    b=checked(ROOT/'bars_checked/train_2016_2025/M5.parquet','b11d0b455f3851e7761bee6e138a37e45641365f90d0d3d490c20903c0bc6679')
    p=b.bid_close.where(b.full_minutes&~b.ambiguous_close&~b.ambiguous_open&~b.same_ms_conflict)
    p.index=pd.DatetimeIndex(b.available_utc)+pd.Timedelta(seconds=1)
    p=p[p.index.year<=2025]
    def before(n):return p.reindex(z.index-pd.Timedelta(minutes=n)).set_axis(z.index)
    same=(before(5)/before(20)-1)*1e4
    lag=(before(0)/before(5)-1)*1e4
    mid=(z.b0+z.a0)
    rows=[]
    for k in PAIRS:
        ret=z[k+'ret']*(-1 if k=='J' else 1)
        for h,r in [('same15',same),('wait5',lag)]+[(str(h),(z['b'+str(h)]+z['a'+str(h)]-mid)*1e4/mid) for h in [60,300,900,1800,3600,7200]]:
            f=pd.DataFrame(dict(ext=ret,gold=r)).dropna()
            for yr,t in [('all',f)]+list(f.groupby(f.index.year)):
                rows.append(dict(key=k,period=h,year=yr,n=len(t),corr=t.ext.corr(t.gold),rank=t.ext.rank().corr(t.gold.rank())))
    pd.DataFrame(rows).to_csv(R/'lag_profile.csv',index=False)
    # Alternate fixed slots 135 minutes apart; no adjacent holding overlap.
    mask=(z.index.hour*60+z.index.minute-120)%135==0
    rows=[]
    for k in ['T','X','E','J']:
        d=z[mask&z[k].abs().eq(1)]
        for name,u in [(k,d)]+([(k+'T',d[d.valid&(d.ti60*d[k]>0)])] if k!='T' else []):
            net,gross,cost=pnl(u,u[k],7200)
            r=pd.Series(net,index=u.index)
            rows.append(dict(key=name,n=r.count(),excluded=r.isna().sum(),gross=np.nanmean(gross),spread=np.nanmean(cost),net=r.mean(),years=(r.groupby(r.index.year).sum()>0).sum()))
    pd.DataFrame(rows).to_csv(R/'slots.csv',index=False)
    rows=[]
    for k in ['T','X','XT','E','ET','J','JT']:
        f=out[out.book==k]
        for state,v in f.groupby('state'):
            yr=v.net.groupby(v.index.year).sum()
            low,high=ci(v.net)
            rows.append(dict(key=k,state=state,n=v.net.count(),net=v.net.mean(),total=v.net.sum(),years=(yr>0).sum(),low=low,high=high,no_best=v.net.sum()-yr.max(),top5removed=v.net.sum()-v.net.nlargest(5).sum(),early=v[v.index.year<2021].net.mean(),late=v[v.index.year>=2021].net.mean()))
    pd.DataFrame(rows).to_csv(R/'states_detail.csv',index=False)
    print(pd.DataFrame(rows).query('net>0').round(2).to_string(index=False))
    print(pd.read_csv(R/'slots.csv').round(2).to_string(index=False))
    print(pd.read_csv(R/'lag_profile.csv').query("year=='all'").pivot(index='key',columns='period',values='corr').round(4))
if __name__=='__main__':run()
