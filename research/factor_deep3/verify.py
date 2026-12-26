from train import *
rows=[];factors=[]
assert np.all(quality['stop']<ts)
assert np.isfinite(H[quality.ready]).all()
assert (ts.hour>=2).all()
for yr in [2020,2022,2024]:
    guard()
    arrays,tr,pr=prepare(yr)
    raw=np.load(R/f'mine{yr}.npz')
    x=np.column_stack([base[ends],c]).astype('f')
    z=np.nan_to_num((x-raw['center'])/raw['std']).clip(-5,5)
    feat=np.column_stack([np.ones(len(z)),z,np.tanh(abs(z))])
    mat=[]
    for a,b,k in raw['pairs']:
        u=z[:,a];v=z[:,b]
        mat.append([u*v,u*np.tanh(abs(v)),v*np.tanh(abs(u))][k])
    mat=np.stack(mat,1)
    res=mat-feat@raw['coef']
    for col,val in [('raw',mat),('delta',res)]:
        assert np.allclose(raw[col],val,atol=.0001)
    mask=(ts.year>=yr)&(ts.year<=yr+1)&np.isfinite(y[:,1])
    actual=np.column_stack([np.sign(y[:,1]),np.clip(y[:,1],-80,80)/30])
    residual=actual-feat@raw['target_coef']
    def cross(a,b):
        return np.corrcoef(a[mask].T,b[mask].T)[:a.shape[1],a.shape[1]:]
    for typ,m in [('Raw',mat),('Delta',res)]:
        corr=cross(m,feat[:,1:])
        direct=cross(m,actual)
        adj=cross(m,residual)
        for j,(n,s) in enumerate(zip(raw['names'],raw['direction'])):
            factors.append(dict(fold=yr,kind=typ,name=n,sign=s,maxcorr=abs(corr[j]).max(),direct=s*direct[j,0],adjusted=s*adj[j,0],ret=s*adj[j,1]))
    for name in MODELS:
        data=pack(arrays,name)
        saved=np.load(R/f'pred{yr}_{name}.npy')
        for j,seed in enumerate(SEEDS):
            model=Model().cuda()
            model.load_state_dict(t.load(R/f'{yr}_{name}_{seed}.pt',map_location='cuda',weights_only=True))
            pred=infer(model,data,pr)
            err=abs(pred-saved[j]).max()
            assert err<1e-5
            rows.append(dict(fold=yr,model=name,seed=seed,n=len(pr),error=err))
    del arrays,data
    print(yr,'ok')
z=pd.DataFrame(factors);z.to_csv(R/'increment.csv',index=False)
print(z.groupby(['fold','kind'])[['maxcorr','direct','adjusted','ret']].mean())
print(z.groupby('kind')[['maxcorr','direct','adjusted','ret']].mean())
check=pd.DataFrame(rows)
assert len(check)==36
check.to_csv(R/'reload.csv',index=False)
print(check.n.sum(),check.error.max())
guard()
