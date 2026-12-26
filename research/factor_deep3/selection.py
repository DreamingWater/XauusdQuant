from forecast import *
p=pd.read_parquet(R/'forecast.parquet')
v=pd.read_parquet(R/'trades.parquet')
checks=[];scores=[]
for m in names:
    part=p[p.model==m]
    sides=[];valid=[]
    for h in hours:
        w=part[part.h==h]
        assert w.index.equals(ts[ts.year>=2020])
        sides.append(w[['buy','sell']].values)
        valid.append(w[['buy','sell']].values>w.valueCut.values[:,None])
    val=np.column_stack(sides);mask=np.column_stack(valid)
    choices=np.where(mask,val,-np.inf).argmax(1)
    actual=v[(v.model==m)&(v.strategy=='value')&(v.term==0)]
    seen=set()
    for j in np.flatnonzero(mask.any(1)):
        tm=w.index[j]
        if tm.date() in seen:continue
        seen.add(tm.date())
        a=actual.loc[tm]
        assert a.h==hours[choices[j]//2] and a.side==1-2*(choices[j]%2) and np.isclose(a.expected,val[j,choices[j]])
    assert len(seen)==len(actual)
    for yr in [2020,2022,2024]:
        take=(w.index.year>=yr)&(w.index.year<=yr+1)
        for i,h in enumerate(hours):
            z=mask[take,2*i:2*i+2].any(1)
            dates=np.unique(w.index[take][z].date)
            subset=actual[(actual.index.year>=yr)&(actual.index.year<=yr+1)]
            checks.append(dict(model=m,fold=yr,h=h,opportunities=z.sum(),days=len(dates),picked=(subset.h==h).sum(),maxvalue=val[take,2*i:2*i+2].max()))
for m in prior+names:
    for yr in [2020,2022,2024]:
        a=p[(p.model==m)&(p.h==2)&(p.fold==yr)]
        yy=truth[(ts.year>=yr)&(ts.year<=yr+1),1,:]
        valid=np.isfinite(yy[:,0]);score=a.score.values[valid];r=yy[valid]
        lo,hi=np.quantile(score,[.1,.9])
        scores.append(dict(model=m,fold=yr,**metrics(score,r[:,0]),bottom_short=r[score<lo,2].mean(),top_long=r[score>hi,1].mean()))
checks=pd.DataFrame(checks);scores=pd.DataFrame(scores)
checks.to_csv(R/'choice_check.csv',index=False);scores.to_csv(R/'rank_check.csv',index=False)
print(checks[checks.model=='Delta'].to_string(index=False));print(scores[scores.model=='Delta'].round(4).to_string(index=False))
print(pd.read_csv(R/'trading.csv').query("mode=='direction'").pivot(index='model',columns='h',values='net').round(3))
guard()
