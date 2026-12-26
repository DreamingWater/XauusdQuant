from design import *
PRIMARY=['T','X','XT','E','ET','J','JT']
H=[10,30,60,300,900,1800,3600,7200,14400]
ID=np.random.default_rng(701).integers(0,40,(20000,40))
def ci(s):
    v=s.groupby(s.index.year*4+s.index.quarter).agg(['sum','count']).reindex(range(8065,8105),fill_value=0)
    assert v['count'].sum()==s.count()
    sample=v.to_numpy()[ID].sum(axis=1)
    valid=sample[:,1]>0
    if not valid.any():return np.nan,np.nan
    return np.quantile(sample[valid,0]/sample[valid,1],[.025/7,1-.025/7])
def pnl(x,s,h,lag=0):
    def field(k,n):return x[k+str(n)].to_numpy()
    b=field('b',lag);a=field('a',lag)
    bb=field('b',h);aa=field('a',h)
    den=(b+a)
    side=s.to_numpy()
    # Entry must already be filled before the scheduled exit instruction.
    ok=field('t',lag)<x.index.as_unit('ms').asi8+1000*h
    den=np.where(ok & x.index.notna(),den,np.nan)
    r=np.where(side==1,bb-a,b-aa)*20000/den-3
    gross=(bb+aa-den)*10000/den*side
    cost=(aa-bb+a-b)*10000/den
    assert np.allclose(r,gross-cost-3,equal_nan=True)
    return r,gross,cost
def evaluate(x,z):
    v=x[['book','side','state','valid','confirmed','control','ti60','vol','move','spread0']].copy()
    control=z.reindex(x.control)
    for h in H:
        v['p'+str(h)]=pnl(x,x.side,h)[0]
        v['c'+str(h)]=pnl(control,x.side,h)[0]
    v['entry']=x.t0;v['exit']=x.t7200
    v['net'],v['gross'],v['spread']=pnl(x,x.side,7200)
    v['delay']=pnl(x,x.side,7200,30)[0]
    v['same']=v.gross*v.side-v.spread-3
    v['reverse']=-v.gross-v.spread-3
    v['delta']=v.net-v.c7200
    v['expected']=np.nan;v['pool_n']=np.nan
    def bins(w):return (w.index.year*4+w.index.quarter)*100+w.index.hour*2+w.side.to_numpy()
    v=v.rename_axis('decision').reset_index()
    for key in PAIRS:
        base=v[v.book==key].set_index('decision')
        target=v[v.book==key+'T'].set_index('decision')
        assert base[base.confirmed].index.equals(target.index)
        group=base.net.groupby(bins(base))
        for field,m in [('expected','mean'),('pool_n','count')]:
            v.loc[v.book==key+'T',field]=group.transform(m).reindex(target.index).values
    return v.set_index('decision')
def metric(g):
    r=g.net.dropna();eq=np.r_[0,r.cumsum()]
    return dict(n=len(r),miss=g.entry.isna().sum(),unknown=(g.exit.isna()&g.entry.notna()).sum(),total=r.sum(),net=r.mean(),gross=g.gross.mean(),spread=g.spread.mean(),pf=r[r>0].sum()/(-r[r<0].sum()) if (r<0).any() else np.nan,win=100*(r>0).mean(),dd=(np.maximum.accumulate(eq)-eq).max(),delta=g.delta.mean(),direction=(g.net-g['same']).mean(),inc=(g.net-g.expected).mean())
def summarize(d):
    totals=[];seg=[];path=[]
    for k,g in d.groupby('book'):
        assert g.index.is_monotonic_increasing and g.index.normalize().is_unique
        s=metric(g)
        year=g.net.groupby(g.index.year).sum()
        state=g[g.state!=9].groupby('state').net.agg(['count','sum']).reindex([-1,0,1,2],fill_value=0.)
        lo,hi=ci(g.net);dl,dh=ci(g.delta);il,ih=ci(g.net-g.expected)
        j=g[g.delta.notna()]
        s.update(book=k,primary=k in PRIMARY,years=(year>0).sum(),early=g[g.index.year<2021].net.mean(),late=g[g.index.year>=2021].net.mean(),low=lo,high=hi,
            n_pair=len(j),coverage=len(j)/s['n'],pair=j.net.mean(),control=j.c7200.mean(),dl=dl,dh=dh,il=il,ih=ih,
            equal=g.expected[g.net.notna()].mean(),distinct=(g.pool_n>1).sum(),delay=g.delay.mean(),delay_n=g.delay.count(),
            no_extra=s['net']+3,double=s['net']-3,reverse=g.reverse.mean(),long=g.same.mean(),no_best=s['total']-year.max(),no_top5=s['total']-g.net.nlargest(5).sum(),
            state_ok=(state['sum']>0).sum(),min_n=state['count'].min())
        s['pass_gate']=(k in PRIMARY and s['n']>=300 and s['unknown']==0 and min(s['early'],s['late'],s['double'],s['delay'],lo,dl)>0 and s['pf']>=1.2 and s['years']>=7 and s['coverage']>=.6 and s['state_ok']>=3 and s['min_n']>=30 and (len(k)==1 or il>0))
        totals.append(s)
        for field,labels in [('year',g.index.year),('state',g.state),('side',g.side),('utc',g.index.hour)]:
            for val,a in g.groupby(labels):seg.append(dict(book=k,field=field,value=val,**metric(a)))
        for h in H:
            r=g['p'+str(h)];c=g['c'+str(h)]
            path.append(dict(book=k,seconds=h,n=r.count(),net=r.mean(),matched=(r-c).count(),diff=(r-c).mean(),positive=(r.groupby(r.index.year).sum()>0).sum()))
    for nm,rows in [('results',totals),('segments',seg),('decay',path)]:
        pd.DataFrame(rows).to_csv(R/(nm+'.csv'),index=False)
    a=pd.DataFrame(totals).set_index('book')
    print(a[['n','unknown','gross','spread','net','delta','inc','years','state_ok','pass_gate']].round(3).to_string())
    print(pd.DataFrame(path).pivot(index='book',columns='seconds',values='net').loc[PRIMARY].round(2))
if __name__=='__main__':
    guard()
    d=evaluate(pd.read_parquet(R/'books.parquet'),pd.read_parquet(R/'opportunities.parquet'))
    d.to_parquet(R/'outcomes.parquet')
    d[d.net.isna()|d.delay.isna()|(d.control.notna()&d.c7200.isna())].to_csv(R/'exceptions.csv')
    summarize(d)

