from guard import *
import pandas as pd,numpy as np
from scipy.special import expit
from sklearn.metrics import roc_auc_score
guard()
path=ROOT/'micro_study/opportunities.parquet'
assert sha(path)=='e55afcb6469924f2ed7e06076e099fe94bb5942d43cdc5aa6aebea2ff23d8bb2'
d=pd.read_parquet(path)
idx=d.index
assert idx.year.max()==2025 and idx.year.min()==2016
ends=np.where((idx.to_series().diff(7)==pd.Timedelta(minutes=105)).values&(idx.hour<16))[0]
ts=idx[ends]
w=d.loc[ts]
old=ROOT/'factor_deep2/predictions.parquet'
assert sha(old)=='ce58f1e7c5192f3d63abc755ab1455073a7b71abb05f91dbb0c4c39fee59476c'
p=pd.read_parquet(old)
prior=['Tplus','MSssl','Symbol','PatchSSL']
names=['Short','D1','D5','D20','Raw','Delta']
hours=[1,2,4]
truth=[]
for h in hours:
    b=w.b0;a=w.a0;u=w['b'+str(h*3600)];v=w['a'+str(h*3600)]
    truth.append(np.stack([((u+v)/(b+a)-1)*10000,(u-a)*20000/(a+b)-3,(b-v)*20000/(a+b)-3],1))
truth=np.stack(truth,axis=1)
def positions(yr):
    return (ts.year>=yr-1)&(ts.year<=yr+1)
def new_model(m,yr):
    v=np.load(R/f'pred{yr}_{m}.npy')
    assert v.shape==(2,positions(yr).sum(),3,8) and np.isfinite(v).all()
    return v.astype('float64')
def previous(m,yr):
    z=p[(p.fold==yr)&(p.model==m)]
    assert z.index.equals(ts[positions(yr)])
    return z[['h1','h2','h4']].values
draw=np.random.default_rng(781).multinomial(24,np.ones(24)/24,20000)
def ci(v,level=.025):
    s=v.groupby((v.index.year-2020)*4+v.index.quarter-1).agg(['sum','count']).reindex(range(24),fill_value=0)
    n=draw@s['count'].values
    if not n.any():return np.nan,np.nan
    return np.quantile((draw@s['sum'].values)[n>0]/n[n>0],[level,1-level])
def metrics(pred,y):
    keep=np.isfinite(y)
    pred=pred[keep];y=y[keep]
    return dict(n=len(y),acc=100*np.mean(pred*y>0),up=100*np.mean(pred[y>0]>0),down=100*np.mean(pred[y<0]<0),bal=50*(np.mean(pred[y>0]>0)+np.mean(pred[y<0]<0)),auc=roc_auc_score(y[y!=0]>0,pred[y!=0]),long_pct=100*np.mean(pred>0),ic=np.corrcoef(pred,y)[0,1] if np.std(pred)>1e-9 else np.nan)
def distribution(x,y):
    v=np.isfinite(y[:,0]);x=x[v];y=y[v]
    change=y[:,0];q=x[:,1:4]*30
    assert (np.diff(q,axis=1)>=0).all()
    err=change[:,None]-q
    return dict(pinball=np.maximum(err*np.array([.1,.5,.9]),err*np.array([-.9,-.5,-.1])).mean(),low=100*np.mean(change<q[:,0]),high=100*np.mean(change>q[:,2]),coverage=100*np.mean((change>=q[:,0])&(change<=q[:,2])),width=np.mean(q[:,2]-q[:,0]),mae=np.mean(abs(err[:,1])),direction_brier=np.mean((expit(x[:,0])-(change>0))**2),profit_brier=np.mean((expit(x[:,4:6])-(y[:,1:]>0))**2),value_rmse=np.sqrt(np.mean((30*x[:,6:8]-y[:,1:])**2)))
def fit_value(a,y):
    mask=np.isfinite(y)
    a=a[mask];y=y[mask]
    slope=np.clip(np.mean((a-a.mean())*(y-y.mean()))/(np.var(a)+1e-12),0,1)
    return y.mean()-a.mean()*slope,slope
def run():
    cuts=[];preds=[];annual=[];metrics_list=[];dist=[];seedstats=[];models={};full={}
    evalmask=ts.year>=2020
    testidx=ts[evalmask]
    y=truth[evalmask]
    for m in prior+names:
        scores=[];raw=[];foldpred=[]
        for yr in [2020,2022,2024]:
            pos=positions(yr)
            ti=ts[pos]
            cal=ti.year==yr-1;test=~cal
            assert ti[cal].max()+pd.Timedelta(hours=5)<ti[test].min()
            if m in names:
                each=new_model(m,yr)
                x=each.mean(0)
                z=x[:,:,0]
                raw.append(each[:,test])
            else:z=previous(m,yr)
            scores.append(z[test])
            for j,h in enumerate(hours):
                block=pd.DataFrame(index=ti[test])
                block['fold']=yr;block['model']=m;block['h']=h
                block['score']=z[test,j];block['cut']=np.quantile(abs(z[cal,j]),.9)
                if m in names:
                    for k,side in enumerate(['buy','sell']):
                        u=x[:,j,6+k]*30
                        intercept,slope=fit_value(u[cal],truth[pos,j,1+k][cal])
                        block[side+'Raw']=u[test]
                        block[side+'Prob']=expit(x[test,j,4+k])
                        block[side]=intercept+slope*u[test]
                        cuts.append(dict(fold=yr,model=m,h=h,side=side,intercept=intercept,slope=slope))
                        if k==0:best=intercept+slope*u[cal]
                        else:best=np.maximum(best,intercept+slope*u[cal])
                    block['valueCut']=max(0,np.quantile(best,.90))
                    block[['q10','q50','q90']]=x[test,j,1:4]*30
                foldpred.append(block)
        a=np.vstack(scores)
        models[m]=a
        preds.extend(foldpred)
        if m in names:
            each=np.concatenate(raw,axis=1)
            full[m]=each.mean(0)
            for seed,arr in zip([876,1771],each):
                seedstats.append(dict(model=m,seed=seed,**metrics(arr[:,1,0],y[:,1,0])))
            for j,h in enumerate(hours):dist.append(dict(model=m,h=h,**distribution(full[m][:,j,:],y[:,j,:])))
    models['Long']=np.ones_like(a)
    for m,a in models.items():
        for j,h in enumerate(hours):
            metrics_list.append(dict(model=m,h=h,**metrics(a[:,j],y[:,j,0])))
        for yr in range(2020,2026):
            keep=testidx.year==yr
            annual.append(dict(model=m,year=yr,**metrics(a[keep,1],y[keep,1,0])))
    out=pd.concat(preds).rename_axis('time')
    out.to_parquet(R/'forecast.parquet')
    comparisons=[]
    for h,j in zip(hours,range(3)):
        v=np.isfinite(y[:,j,0])
        for i,(a,b) in enumerate([('Delta','MSssl'),('Delta','Tplus'),('D1','Short'),('D5','D1'),('D20','D5'),('Raw','D20'),('Delta','Raw'),('Delta','D20'),('Delta','Long')]):
            diff=(models[a][v,j]*y[v,j,0]>0).astype(float)-(models[b][v,j]*y[v,j,0]>0).astype(float)
            diff=pd.Series(diff*100,index=testidx[v])
            lo,hi=ci(diff,.0125 if i<2 and h==2 else .025)
            comparisons.append(dict(h=h,a=a,b=b,gain=diff.mean(),low=lo,high=hi,wins=(diff.groupby(diff.index.year).mean()>0).sum()))
    for key,rows in [('scores',metrics_list),('cuts',cuts),('annual',annual),('distribution',dist),('pairs',comparisons),('seeds',seedstats)]:
        pd.DataFrame(rows).to_csv(R/(key+'.csv'),index=False)
    print(pd.DataFrame(metrics_list).query('h==2').round(4))
    guard()
if __name__=='__main__':run()

