from ticks import *
from fx import jobs
PAIRS={'X':'XAGUSD','E':'EURUSD','J':'USDJPY'}
def sources():
    parts={'E':[],'J':[]};manifest=[]
    for name,url in jobs():
        file=R/'raw'/name
        y=pd.read_parquet(file)
        i=pd.DatetimeIndex(pd.to_datetime(y.time,unit='s',utc=True))
        m=name.split('_5_')[-1][:7]
        assert i.is_monotonic_increasing and i.is_unique and (i.strftime('%Y-%m')==m).all()
        ok=(y.low>0)&(y.high>=y[['open','close']].max(axis=1))&(y.low<=y[['open','close']].min(axis=1))&(y.volume>0)&(y.time%300==0)
        key='E' if 'EURUSD' in name else 'J'
        manifest.append(dict(pair=key,month=m,n=len(y),valid=ok.sum(),sha=sha(file),url=url))
        parts[key].append(y.close.set_axis(i)[ok.values])
    v={k:pd.concat(p) for k,p in parts.items()}
    v['X']=checked(ROOT/'r4_run/xag.parquet','ce110315a3d1e145977343525532ed159d04499f7f6c272ca0de0e5a2c59a9e3').close
    for key,series in v.items():
        ix=series.index
        assert ix.is_unique and ix.is_monotonic_increasing and ix.year.min()==2016 and ix.year.max()==2025
        print(key,len(series),ix.min(),ix.max(),flush=True)
    return v,pd.DataFrame(manifest)
def q(s,p):return s.abs().shift().rolling(480,min_periods=360).quantile(p)
def gold():
    b=checked(ROOT/'bars_checked/train_2016_2025/M15.parquet','2d5a5d7c2644b59f6bb8f7f9419045d3ec6c6c993c4e67902f1f9a782fc8ba89')
    p=b.bid_close.where(b.full_minutes&~b.ambiguous_close&~b.ambiguous_open&~b.same_ms_conflict)
    p.index=pd.DatetimeIndex(b.available_utc)+pd.Timedelta(seconds=1)
    p=p[p.index.year<2026]
    return (p/p.shift()-1).where(p.index.to_series().diff()==pd.Timedelta(minutes=15))*10000
def cross(p,v,delay=0):
    y=pd.DataFrame(index=p.index)
    for key,s in v.items():
        f=(s.pct_change(3,fill_method=None)*10000).where(s.index.to_series().diff(3)==pd.Timedelta(minutes=15))
        f.index+=pd.Timedelta(minutes=10+delay,seconds=1)
        f=f.reindex(p.index)
        threshold=q(f,.95)
        scale=1 if key=='X' else q(p,.5)/q(f,.5).replace(0,np.nan)
        size=f.abs()*scale
        y[key+'ret']=f
        y[key]=((1 if key!='J' else -1)*np.sign(f)).where((f.abs()>threshold)&(p.abs()<size/3),0).where(size.notna()&threshold.notna())
    return y
def first(z):
    return z.loc[~z.index.normalize().duplicated()]
def build():
    guard()
    v,meta=sources()
    p=gold()
    a=cross(p,v);b=cross(p,v,5)
    z=signals()[['price','spread0','move','vol','state','X','silver']].copy()
    assert np.allclose(z.move,p.loc[z.index],equal_nan=True)
    assert np.allclose(z.silver,a.loc[z.index,'Xret'],equal_nan=True)
    assert np.allclose(z.X,a.loc[z.index,'X'],equal_nan=True)
    z=z.drop(columns=['X','silver']).join(a).join(b.add_prefix('lag'))
    t=pd.read_parquet(R/'ticks.parquet')
    assert z.index.equals(t.index)
    z=z.join(t)
    z['valid']=(z.age<=5000)&(z.m60>=10)&(z.gap<=10000)
    z['T']=np.sign(z.ti60).where(z.ti60.abs()>=.2,0).where(z.valid)
    agree=(z.ti60*z.ti10>0)&(z.ti60*z.ti300>0)&(z.m10>=3)
    z['Multi']=z['T'].where(agree,0)
    z['Fast']=z['T'].where(z.n60*4>2*(z.n300-z.n60),0)
    z['Eff']=z['T'].where(z.eff*np.sign(z.ti60)>=.3,0)
    z['Recover']=z['T'].where(z.peak>=2*z['last'],0)
    z['Asym']=np.sign(z.asym).where(z.valid&(z.asym.abs()>=.1),0)
    orig=checked(ROOT/'mechanism_run/events.parquet','7f9ab3f754b1ff6db2359cfd6e9a9abd455f7458b7b83e701b4ee6c50b3ca6a4')
    assert first(z[z.X.abs()==1]).index.equals(orig.index[orig.key=='X'])
    for k in PAIRS:print(k,z[k].count(),len(first(z[z[k].abs()==1])))
    return z,meta
def bucket(i):return (i.year*4+i.quarter)*1500+i.hour*60+i.minute
def pair(z,u,key,confirm):
    # Match on only pre-order covariates. No pnl or future direction enters distance.
    mat=np.log(np.c_[z.vol,z.move.abs()+1,z.spread0+.1])
    ix=z.index
    avail=z[key].eq(0)
    if confirm:avail&=z.valid
    ids=np.flatnonzero(avail)
    group=pd.Series(ids).groupby(bucket(ix[ids])).apply(np.array).to_dict()
    taken=set();results=[]
    days=ix.as_unit('ms').asi8//86400000
    s=np.sign(z.ti60.to_numpy())
    for i,tag,side in zip(ix.get_indexer(u.index),bucket(u.index),u.side):
        out=-1
        if tag in group:
            idx=group[tag]
            diff=np.abs(mat[idx]-mat[i])
            ok=(diff<=np.log([2,3,3])).all(axis=1)
            if confirm:ok&=s[idx]==side
            for j in idx[np.argsort(diff.sum(axis=1),kind='stable') if ok.all() else np.argsort(np.where(ok,diff.sum(axis=1),np.inf),kind='stable')[:ok.sum()]]:
                if days[j]!=days[i] and days[j] not in taken:
                    taken.add(days[j]);out=j;break
        results.append(out)
    idx=np.array(results)
    return ix.take(idx).where(idx>=0,pd.NaT)
def books(z):
    out=[]
    for key in ['T','Multi','Fast','Eff','Recover','Asym',*PAIRS,*['lag'+s for s in PAIRS]]:
        u=first(z[z[key].abs()==1]).copy()
        u['side']=u[key].astype(int)
        u['confirmed']=u.valid&(u.ti60*u.side>0)
        u['book']=key
        u['control']=pd.Series(pd.NaT,index=u.index,dtype='datetime64[ns, UTC]')
        if key=='T' or key in PAIRS:
            u['control']=pair(z,u,key,False)
        out.append(u)
        if key in PAIRS:
            f=u[u.confirmed].copy()
            f['control']=pair(z,f,key,True)
            f['book']=key+'T'
            out.append(f)
            out.append(u[~u.confirmed&u.valid].assign(book=key+'Reject'))
    return pd.concat(out)
if __name__=='__main__':
    z,meta=build()
    meta.to_csv(R/'fx_manifest.csv',index=False)
    a=books(z)
    print(a.groupby('book').control.agg(['size','count']))
    z.to_parquet(R/'opportunities.parquet')
    a.to_parquet(R/'books.parquet')

