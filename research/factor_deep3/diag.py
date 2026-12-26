from forecast import *
fore=pd.read_parquet(R/'forecast.parquet')
# calibration-year unconditional distribution benchmark, common sign controls and timing
bench=[];controls=[];buckets=[]
for m in ['History']+names:
    for j,h in enumerate(hours):
        X=[];Y=[]
        for yr in (2020,2022,2024):
            cal=truth[(ts.year==yr-1)&np.isfinite(truth[:,j,0]),j]
            z=truth[(ts.year>=yr)&(ts.year<=yr+1),j]
            if m=='History':
                logits=lambda u:np.log(u/(1-u))
                probs=logits((cal>0).mean(0))
                row=np.r_[probs[0],np.quantile(cal[:,0],[.1,.5,.9])/30,probs[1:],cal[:,1:].mean(0)/30]
                X.append(np.tile(row,(len(z),1)))
            else:X.append(new_model(m,yr).mean(0)[ts[positions(yr)].year>=yr,j])
            Y.append(z)
        bench.append(dict(model=m,h=h,**distribution(np.vstack(X),np.vstack(Y))))
    if m=='History':continue
    u=fore[fore.model==m]
    for h in hours:
        a=u[u.h==h].copy()
        long=a.buy>=a.sell
        a['best']=a[['buy','sell']].max(axis=1)
        y=truth[ts.year>=2020,hours.index(h)]
        a['outcome']=np.where(long,y[:,1],y[:,2])
        for key,w0 in a.groupby(pd.cut(a.best,[-np.inf,-5,-2,0,2,5,np.inf]),observed=True):
            buckets.append(dict(model=m,h=h,bin=str(key),n=w0.outcome.count(),expected=w0.best.mean(),real=w0.outcome.mean()))
for m in prior+names:
    a=fore[(fore.model==m)&(fore.h==2)]
    take=(a.index.hour.isin([4,7,10,13]))&(a.index.minute==0)
    controls.append(dict(model=m,**metrics(a.score.values[take],truth[ts.year>=2020,1,0][take])))
pd.DataFrame(bench).to_csv(R/'dist_benchmark.csv',index=False)
pd.DataFrame(controls).to_csv(R/'isolated.csv',index=False)
pd.DataFrame(buckets).to_csv(R/'value_bins.csv',index=False)
tr=pd.read_parquet(R/'trades.parquet')
tt=tr[(tr.strategy=='value')&(tr.term==0)&(tr.model=='Delta')]
if len(tt):
    assert (tt.expected>tt.valueCut).all()
    assert tt.index.is_unique
    print(tt.groupby('h').net.agg(['count','mean','sum']))
for _,grp in tr.groupby(['model','strategy','term']):
    assert grp.index.normalize().is_unique
    assert grp.h.isin(hours).all()
    assert np.allclose(grp.net,np.where(grp.side>0,grp.bexit-grp.a0,grp.b0-grp.aexit)*20000/(grp.a0+grp.b0)-3,equal_nan=True)
print(pd.DataFrame(bench).query('h==2').round(4).to_string(index=False))
guard()
