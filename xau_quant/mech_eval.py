from .mech_events import *
def pnl(g,late,ix,side,h,delay=False):
    d=ix+pd.Timedelta(hours=h)
    t=(late if delay else g).reindex(ix)
    q=g.reindex(d)
    b,a=t.bid.values,t.ask.values
    bb,aa=q.bid.values,q.ask.values
    s=side
    mid=(a+b)*.5
    gross=((bb+aa)*.5-mid)*s*1e4/mid
    spread=(a-b+aa-bb)*5000/mid
    cash=np.where(s>0,bb-a,b-aa)*1e4/mid-3
    assert np.allclose(cash,gross-spread-3,equal_nan=True)
    return dict(entry=t.when.values,exit=q.when.values,gross=gross,spread=spread,net=cash,
        status=np.select([np.isnan(a),np.isnan(aa)],[1,2],0))
def paths(grid,ix,s,h):
    j=grid.index.get_indexer(ix)
    assert (j>=0).all()
    b=grid.bid.values;a=grid.ask.values
    p=j[:,None]+np.arange(1,h*12+1)
    mid=(a[j]+b[j])/2
    y=np.where(s[:,None]==1,b[p]-a[j,None],b[j,None]-a[p])*10000/mid[:,None]-3
    full=np.isfinite(y).all(axis=1)
    v={'complete':full,'mfe':np.max(y,axis=1),'mae':np.min(y,axis=1)}
    for k in [3,6,12,24,48,96]:
        if k<=h*12:v['p'+str(5*k)]=y[:,k-1]
    return v
def run():
    ev=pd.read_parquet(R/'events.parquet')
    grid=pd.read_parquet(ROOT/'r7_run/grid.parquet')
    late=pd.read_parquet(R/'delay.parquet')
    development(grid.index);development(late.index)
    res=[]
    for h in [1,2,4,8]:
        f=ev[ev.index.hour*60+ev.index.minute<=(660 if h==8 else 900)].copy()
        ix=f.index;s=f.side.values
        f['hours']=h
        for prefix,clock,lag in [('',ix,False),('delay_',ix,True),('control_',pd.DatetimeIndex(f.control),False)]:
            for k,v in pnl(grid,late,clock,s,h,lag).items():f[prefix+k]=v
        for k,v in paths(grid,ix,s,h).items():f[k]=v
        assert np.allclose(f['p'+str(h*60)],f.net,equal_nan=True)
        f['long']=f.gross*s-f.spread-3
        f['opposite']=-f.gross-f.spread-3
        f['diff']=f.net-f.control_net
        res.append(f)
    data=pd.concat(res).rename_axis('decision')
    data.to_parquet(R/'execution.parquet')
    data[(data.status>0)|(data.delay_status>0)|((data.control_status>0)&data.control.notna())].to_csv(R/'exceptions.csv')
def metric(g):
    v=g.net.dropna()
    eq=np.r_[0,v.cumsum()]
    return dict(n=len(v),unknown=(g.status==2).sum(),miss=(g.status==1).sum(),gross=g.gross.mean(),spread=g.spread.mean(),
        net=v.mean(),total=v.sum(),wins=(v>0).mean()*100,pf=v[v>0].sum()/-v[v<0].sum() if (v<0).any() else np.nan,
        dd=(np.maximum.accumulate(eq)-eq).max(),matched=g['diff'].count(),delta=g['diff'].mean())
months=pd.period_range('2016-01','2025-12',freq='M').astype(str)
ids=(np.random.default_rng(101).integers(0,120,(20000,40,1))+np.arange(3))%120
weights=np.zeros((len(ids),120),dtype=np.int16)
for j in range(3):np.add.at(weights,(np.arange(len(ids))[:,None],ids[:,:,j]),1)
def interval(x):
    z=x.groupby(x.index.strftime('%Y-%m')).agg(['sum','count']).reindex(months,fill_value=0)
    b=weights@z.to_numpy(dtype=float)
    return np.quantile(b[b[:,1]>0,0]/b[b[:,1]>0,1],[.025/8,1-.025/8])
def summarize():
    d=pd.read_parquet(R/'execution.parquet')
    totals=[];by=[];curve=[]
    for (k,h),g in d.groupby(['key','hours']):
        if not len(g):continue
        s=metric(g)
        y=g.net.groupby(g.index.year).sum()
        states=g[g.state!=9].groupby('state').net.agg(['count','sum']).reindex([-1,0,1,2],fill_value=0)
        lo,hi=interval(g.net);dl,dh=interval(g['diff'])
        paired=g.dropna(subset=['diff'])
        delayed=g.dropna(subset=['net','delay_net'])
        s.update(key=k,h=h,years=(y>0).sum(),early=g[g.index.year<=2020].net.mean(),late=g[g.index.year>=2021].net.mean(),
            no_extra=g.net.mean()+3,double=g.net.mean()-3,delay=delayed.delay_net.mean(),late_n=len(delayed),delay_effect=(delayed.delay_net-delayed.net).mean(),
            low=lo,high=hi,dl=dl,dh=dh,control=paired.control_net.mean(),event=paired.net.mean(),
            coverage=len(paired)/s['n'],ratio=(paired.vol/paired.control_vol).median(),long=g.long.mean(),reverse=g.opposite.mean(),
            state_min=states['count'].min(),state_pos=(states['sum']>0).sum(),no_best5=g.net.sum()-g.net.nlargest(5).sum(),
            no_best_year=g.net.sum()-y.max(),no2025=g[g.index.year<2025].net.mean())
        s['passed']=(h==2 and s['n']>=300 and s['unknown']==0 and min(s['early'],s['late'],s['double'],s['delay'],lo,dl)>0 and s['years']>=7 and s['pf']>=1.2 and s['coverage']>=.6 and s['state_min']>=30 and s['state_pos']>=3)
        totals.append(s)
        for field,groups in [('year',g.index.year),('state',g.state),('side',g.side),('hour',g.index.hour)]:
            for value,w in g.groupby(groups):
                by.append(dict(key=k,h=h,field=field,value=value,**metric(w)))
        w=g[g.complete]
        curve.append(dict(key=k,h=h,full=len(w),mfe=w.mfe.median(),mae=w.mae.median(),**{f'm{n}':w['p'+str(n)].mean() for n in [15,30,60,120,240,480] if n<=h*60}))
    a=pd.DataFrame(totals)
    a.to_csv(R/'results.csv',index=False)
    pd.DataFrame(by).to_csv(R/'segments.csv',index=False)
    pd.DataFrame(curve).to_csv(R/'paths.csv',index=False)
    print(a.query('h==2')[['key','n','unknown','gross','spread','net','delta','low','high','dl','dh','years','passed']].round(2).to_string(index=False))
    print(a.pivot(index='key',columns='h',values='net').round(2))
if __name__=='__main__':run();summarize()

