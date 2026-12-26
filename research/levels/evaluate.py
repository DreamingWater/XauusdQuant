from study import *
rng=np.random.default_rng(112)
draw=rng.multinomial(40,np.ones(40)/40,20000)
def ci(y):
    v=y.groupby((y.index.year-2016)*4+y.index.quarter-1).agg(['sum','count']).reindex(range(40),fill_value=0)
    nums=draw@v['sum'].values
    dens=draw@v['count'].values
    return np.nanquantile(np.divide(nums,dens,out=np.full_like(nums,np.nan),where=dens>0),[.025/16,1-.025/16])
def outcomes(x,h):
    x=x.copy()
    y='x'+str(h)
    def calc(e,f,sg):
        ib,ia,ob,oa=[x[k] for k in [e+'b',e+'a',f+'b',f+'a']]
        den=(ia+ib)/2
        gross=sg*((ob+oa)/2-den)*10000/den
        cost=(ia-ib+oa-ob)*5000/den
        net=pd.Series(np.where(sg>0,ob-ia,ib-oa),index=x.index)*10000/den-3
        assert np.allclose(gross-cost-3,net,equal_nan=True)
        return gross,cost,net
    x['gross'],x['spread'],x['net']=calc('in',y,x.sign)
    x['reverse']=calc('in',y,-x.sign)[2]
    x['delay']=calc('slow',y,x.sign)[2].where(x.slowt<x.index.as_unit('ms').asi8+h*1000)
    x['prev']=calc('prev','end',x.sign)[2]
    x['differs']=x.net-x.prev
    invalid=~(x.intime<x.index.as_unit('ms').asi8+h*1000)
    x.loc[invalid,['net','reverse','differs','gross','spread']]=np.nan
    return x
def stats(x):
    y=x.net.dropna()
    return dict(n=len(y),missing=len(x)-len(y),net=y.mean(),gross=x.gross.mean(),spread=x.spread.mean(),win=(y>0).mean()*100,pf=y.clip(lower=0).sum()/max(.00001,-y.clip(upper=0).sum()),median=y.median(),total=y.sum())
def evaluate():
    guard()
    files=sorted(R.glob('chunk_*.parquet'))
    assert len(files)==20
    audit=pd.concat([pd.read_csv(f) for f in sorted(R.glob('check_*.csv'))])
    assert audit.month.tolist()==[str(m) for m in pd.period_range('2016-01','2025-12',freq='M')]
    audit.to_csv(R/'months.csv',index=False)
    a=pd.concat([pd.read_parquet(f) for f in files])
    a['intime']=a['int']
    a['state']=np.select([a.drift>.5,a.drift<-.5],['up','down'],'range')
    assert a.drift.notna().all() and (a.sign.abs()==1).all()
    a['year']=a.index.year
    assert a.year.between(2016,2025).all() and a.index.is_monotonic_increasing
    for pref,lag in [('in',1),('slow',3)]+[('x'+str(h),h) for h in H]:
        v=a[pref+'t']-a.index.as_unit('ms').asi8-lag*1000
        assert ((v>0)&(v<=10000)|v.isna()).all()
    ss=a[a.book.isin(['S','L'])]
    for col,lag in [('sn',0),('gn',0),('sp',10000),('gp',10000)]:
        assert (ss.index.as_unit('ms').asi8-ss[col]-lag).between(1,2000).all()
    assert ((ss.db*ss.sign>=3)&(ss.da*ss.sign>=3)&(ss.move.abs()<1)).all()
    results=[];horizons=[];seg=[];filters=[];trades=[];alltimes=[]
    for k in groups:
        b=a[a.book==k]
        t=b[b['first']]
        assert t.index.equals(b.index[~b.index.normalize().duplicated()])
        main=60 if k in 'SL' else 7200
        for h in H:
            u=outcomes(t,h)
            horizons.append(dict(book=k,h=h,**stats(u)))
        x=outcomes(t,main)
        trades.append(x)
        for field in ['year','state','sign']:
            for key,w in x.groupby(field):seg.append(dict(book=k,field=field,key=key,**stats(w)))
        y=x.net
        ann=y.groupby(x.year).sum()
        state=x.groupby('state').net.agg(['count','mean'])
        lo,hi=ci(y);dl,dh=ci(x.differs)
        z=stats(x)
        z.update(book=k,h=main,early=y[x.year<=2020].mean(),late=y[x.year>2020].mean(),years=(ann>0).sum(),only=y.mean()+3,double=y.mean()-3,delay=x.delay.mean(),delay_n=x.delay.count(),reverse=x.reverse.mean(),lo=lo,hi=hi,matched=x.differs.count(),paired=x.differs.mean(),dl=dl,dh=dh,dropyear=y.sum()-ann.max(),drop5=y.sum()-y.nlargest(5).sum())
        z['passed']=all([z['n']>=300,z['missing']==0,z['years']>=7,z['early']>0,z['late']>0,len(state)==3,state['count'].min()>=30,(state['mean']>0).sum()>=2,z['pf']>=1.2,z['double']>0,z['delay']>0,z['dropyear']>0,z['matched']>=.6*len(x),lo>0,dl>0])
        results.append(z)
        for child in dict(F='W',B='CK',C='K',S='L').get(k,''):
            ok=t[child]!=0
            for passed,mask in [('yes',ok),('no',~ok)]:
                filters.append(dict(base=k,child=child,kept=passed,**stats(x[mask])))
        keep=[];until=0
        for i,stamp in enumerate(b.index.as_unit('ms').asi8):
            if stamp>until:
                keep.append(i);until=stamp+main*1000+10000
        alltimes.append(dict(book=k,**stats(outcomes(b.iloc[keep],main))))
    for name,ls in [('summary',results),('horizons',horizons),('segments',seg),('filters',filters),('intraday',alltimes)]:
        pd.DataFrame(ls).to_csv(R/(name+'.csv'),index=False)
    trades=pd.concat(trades)
    trades.to_parquet(R/'trades.parquet')
    trades[trades.net.isna()|trades.prev.isna()].to_csv(R/'exceptions.csv')
    print(pd.DataFrame(results)[['book','n','missing','gross','net','years','passed']])
    print(audit.sum(numeric_only=True))
    guard()
if __name__=='__main__':evaluate()

