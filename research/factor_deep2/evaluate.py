from guard import *
import pandas as pd,numpy as np
from sklearn.metrics import roc_auc_score
guard()
d=pd.read_parquet(ROOT/'micro_study/opportunities.parquet')
old=ROOT/'factor_transformer/predictions.parquet'
assert sha(old)=='e685572c375139a0a0b20813be917ea0c7e690e8acbade795f63dae9ba16ab02'
prev=pd.read_parquet(old)
prev=prev[prev.model.isin(['Tbase','Tplus'])].drop(columns=['threshold'])
raw=pd.concat([pd.read_parquet(R/f'pred{yr}.parquet') for yr in (2020,2022,2024)])
new=raw.groupby(['time','model','fold'])[['h1','h2','h4']].mean().reset_index().set_index('time')
p=pd.concat([prev,new])
p['threshold']=0.
for (name,yr),block in p.groupby(['model','fold']):
    cal=block[block.index.year==yr-1]
    assert len(cal) and block.index.is_unique
    th=np.quantile(cal.h2.abs(),.9)
    p.loc[(p.model==name)&(p.fold==yr),'threshold']=th
p=p.sort_index()
p.to_parquet(R/'predictions.parquet')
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
    assert z.index.is_unique and z.index.is_monotonic_increasing and z.index.equals(o[o.model=='Tplus'].index)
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
    s['passed']=model=='MSssl' and s['years']>=5 and s['missing']==0 and s['n']>=300 and s['pf']>=1.2 and min(lo,s['delay'],s['double'])>0
    summary.append(s)
for name,rows in [('summary',summary),('annual',annual),('ic',ic),('cuts',cuts)]:pd.DataFrame(rows).to_csv(R/(name+'.csv'),index=False)
pd.concat(records).to_csv(R/'trades.csv')

truth=pd.DataFrame({k:((d['b'+str(k*3600)]+d['a'+str(k*3600)])/(d.b0+d.a0)-1)*10000 for k in [1,2,4]})
def measures(a,y):
    cut=y!=0
    hits=a*y>0
    return dict(n=len(y),zeros=(~cut).sum(),acc=100*hits.mean(),bal=50*(hits[y>0].mean()+hits[y<0].mean()),auc=roc_auc_score(y[cut]>0,a[cut]),positive=100*(a>0).mean(),up=100*hits[y>0].mean(),down=100*hits[y<0].mean(),ic=a.corr(y) if a.nunique()>1 else np.nan)
def limits(v,alpha=.025):
    s=v.groupby((v.index.year-2020)*4+v.index.quarter-1).agg(['sum','count']).reindex(range(24),fill_value=0)
    return np.quantile((draw@s['sum'])/(draw@s['count']),[alpha,1-alpha])
def panel(h):
    scores=o.pivot(columns='model',values='h'+str(h))
    assert scores.notna().all().all()
    scores['Long']=1.
    y=truth[h].reindex(scores.index)
    return scores[y.notna()],y.dropna()
allmetrics=[];byyear=[];paired=[];byseed=[];disjoint=[]
for h in [1,2,4]:
    sc,yy=panel(h)
    for m in sc:
        allmetrics.append(dict(model=m,h=h,**measures(sc[m],yy)))
        if h!=2:continue
        for yr,group in sc[m].groupby(sc.index.year):
            byyear.append(dict(model=m,year=yr,**measures(group,yy.loc[group.index])))
    if h!=2:continue
    hit=sc.mul(yy,axis=0).gt(0).astype(float)*100
    pairs=[('MSssl','Tplus'),('MSssl','Long'),('MSgp','MSbase'),('MSgate','MSgp'),('MSssl','MSgate'),('PatchSSL','Patch'),('PatchSSL','MSssl'),('MSbase','Tbase'),('Symbol','Tplus'),('Symbol','Long')]
    for i,(a,b) in enumerate(pairs):
        diff=hit[a]-hit[b];l,u=limits(diff,.0125 if i<2 else .025)
        paired.append(dict(test=a,control=b,delta=diff.mean(),low=l,high=u,wins=(diff.groupby(diff.index.year).mean()>0).sum()))
    for k,s in sc.items():
        select=(s.index.hour.isin([4,7,10,13]))&(s.index.minute==0)
        disjoint.append(dict(model=k,**measures(s[select],yy[select])))
    for (name,seed),g in raw[raw.index.year>=raw.fold].groupby(['model','seed']):
        a=g.h2.reindex(yy.index)
        assert a.notna().all()
        byseed.append(dict(model=name,seed=seed,**measures(a,yy)))
for name,ls in [('direction',allmetrics),('direction_year',byyear),('contrast',paired),('seed',byseed),('nonoverlap',disjoint)]:
    pd.DataFrame(ls).to_csv(R/(name+'.csv'),index=False)
print(pd.DataFrame(allmetrics).query('h==2').round(4).to_string(index=False))
print(pd.DataFrame(paired).round(4))
print(pd.DataFrame(summary)[['model','n','gross','net','gain','passed']])
guard()
