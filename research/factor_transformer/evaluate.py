from guard import *
import pandas as pd,numpy as np
guard()
d=pd.read_parquet(ROOT/'micro_study/opportunities.parquet')
p=pd.read_parquet(R/'predictions.parquet')
assert p.index.year.max()==2025
o=p[p.index.year>=p.fold].copy()
assert (o.index.year<=o.fold+1).all()
draw=np.random.default_rng(781).multinomial(24,np.ones(24)/24,20000)
def ci(v):
    s=v.groupby((v.index.year-2020)*4+v.index.quarter-1).agg(['sum','count']).reindex(range(24),fill_value=0)
    vals=(draw@s['sum'])/(draw@s['count'])
    return np.quantile(vals,[.025,.975])
def calc(x,side,h=7200,lag=0):
    b=x['b'+str(lag)];a=x['a'+str(lag)]
    bb=x['b'+str(h)];aa=x['a'+str(h)]
    net=(bb-a).where(side>0,b-aa)*20000/(a+b)-3
    gross=((bb+aa)/(a+b)-1)*10000*side
    assert np.allclose(net,gross-(a-b+aa-bb)*10000/(a+b)-3,equal_nan=True)
    return net,gross
summary=[];annual=[];records=[];ic=[];cuts=[]
for model,z in o.groupby('model'):
    assert z.index.is_unique and z.index.is_monotonic_increasing and z.index.equals(o[o.model=='base'].index)
    for yr in [2020,2022,2024]:
        cal=p[(p.fold==yr)&(p.model==model)&(p.index.year==yr-1)]
        th=np.quantile(cal.h2.abs(),.9)
        assert np.allclose(z[z.fold==yr].threshold,th)
        cuts.append(dict(model=model,year=yr,threshold=th))
    x=z.join(d)
    for h in [1,2,4]:
        ret=calc(x,np.ones(len(x)),h*3600)[1]
        pred=x['h'+str(h)]
        ic.append(dict(model=model,h=h,n=ret.count(),ic=pred.corr(ret),rank=pred.corr(ret,method='spearman'),acc=100*((pred*ret).dropna()>0).mean(),scale=pred.std(),real=ret.std()))
    w=x[x.h2.abs()>x.threshold]
    w=w[~w.index.normalize().duplicated()].copy()
    assert (w.t0.dropna()>w.t0.dropna().index.as_unit('ms').asi8).all()
    for lag in [0,30,7200]:
        v=w['t'+str(lag)]-w.index.as_unit('ms').asi8-lag*1000
        assert (v.isna()|v.between(1,60000)).all()
    sd=np.sign(w.h2)
    w['net'],w['gross']=calc(w,sd)
    w['delayed']=calc(w,sd,lag=30)[0]
    w['long']=calc(w,np.ones(len(w)))[0]
    records.append(w[['model','fold','threshold','h2','t0','b0','a0','t7200','b7200','a7200','net','gross','long','delayed']])
    v=w.net
    lo,hi=ci(v);dl,dh=ci(v-w.long)
    ann=v.groupby(v.index.year).mean()
    for yr,r in w.groupby(w.index.year):
        annual.append(dict(model=model,year=yr,n=r.net.count(),net=r.net.mean(),gross=r.gross.mean(),long=r.long.mean()))
    dd=v.fillna(0).cumsum()
    s=dict(model=model,n=v.count(),missing=v.isna().sum(),gross=w.gross.mean(),only=v.mean()+3,net=v.mean(),win=(v.dropna()>0).mean()*100,pf=v.clip(lower=0).sum()/(-v.clip(upper=0).sum()),years=(ann>0).sum(),long=w.long.mean(),gain=(v-w.long).mean(),dl=dl,dh=dh,lo=lo,hi=hi,delay=w.delayed.mean(),double=v.mean()-3,long_pct=(sd>0).mean()*100,drawdown=(dd.cummax().clip(lower=0)-dd).max(),total=v.sum())
    s['passed']=model=='Tplus' and s['years']>=5 and s['missing']==0 and s['n']>=300 and s['pf']>=1.2 and min(lo,s['delay'],s['double'])>0
    summary.append(s)
for name,rows in [('summary',summary),('annual',annual),('ic',ic),('cuts',cuts)]:pd.DataFrame(rows).to_csv(R/(name+'.csv'),index=False)
pd.concat(records).to_csv(R/'trades.csv')
print(pd.DataFrame(summary).round(3).to_string(index=False))
print(pd.DataFrame(ic).query('h==2').round(4))
guard()
