from common import *
import json
H,c,quality,day=history()
day.to_csv(R/'sessions.csv')
quality.to_parquet(R/'asof.parquet',index=False)
print('sessions',len(day),quality.ready.sum(),(day.n<70).sum())
X=np.column_stack([base[ends],c]).astype('f')
names=list(f.columns)+list(c.columns)
pairs=[(i,j,k) for i in range(40) for j in range(i) for k in range(3)]
def features(z,items):
    a,b,k=[t.tensor(col,device='cuda') for col in zip(*items)]
    u=z[:,a];v=z[:,b]
    return t.where(k==0,u*v,t.where(k==1,u*v.abs().tanh(),v*u.abs().tanh()))
def cor(x,y):
    return nn.functional.normalize(x-x.mean(0),dim=0).T@nn.functional.normalize(y-y.mean(0),dim=0)
def run(yr):
    train,disc,val,pr=split(yr)
    train&=quality.ready.values
    disc&=quality.ready.values
    # frozen first-year preprocessing for chronological discovery 
    ref=disc&(ts.year==2016)
    mu=np.nanmean(X[ref],axis=0);sd=np.nanstd(X[ref],axis=0).clip(.001)
    z=t.tensor(np.nan_to_num((X-mu)/sd).clip(-5,5),device='cuda')
    A=t.cat([t.ones_like(z[:,:1]),z,z.abs().tanh()],1)
    Y=t.tensor(np.stack([np.sign(y[:,1]),y[:,1].clip(-80,80)/30],axis=1),device='cuda',dtype=t.float32)
    def rows(m):return t.tensor(np.flatnonzero(m),device='cuda')
    def projection(fit,test):
        i,j=rows(fit),rows(test)
        # solve in double precision
        a=A[i].double()
        reg=t.eye(a.shape[1],device='cuda',dtype=t.float64)*(.005*len(i));reg[0,0]=0
        proj=t.linalg.solve(a.T@a+reg,a.T).float()
        return i,j,proj,Y[j]-A[j]@(proj@Y[i])
    slices=[projection(disc&(ts.year<k),disc&(ts.year==k)) for k in range(2017,yr-2)]
    i,j,P,res=projection(disc,val)
    scores=[]
    for off in range(0,len(pairs),128):
        F=features(z,pairs[off:off+128])
        vals=[]
        for a,b,proj,r in slices:
            u=F[b]-A[b]@(proj@F[a])
            vals.append(cor(u,r))
        scores.append(t.stack(vals,dim=1).cpu().numpy())
        del F
    scores=np.vstack(scores)
    mix=.65*scores[:,:,0]+.35*scores[:,:,1]
    strength=np.abs(mix.mean(1))-.45*mix.std(1)
    rank=np.argsort(-strength)
    short=rank[:96]
    F=features(z,[pairs[k] for k in short])
    coeff=P@F[i]
    residual=F-A@coeff
    verify=cor(residual[j],res).cpu().numpy()
    signed=np.sign(mix[short].mean(1))
    passed=(verify[:,0]*signed>0)&(verify[:,1]*signed>0)
    correlation=cor(residual[i],residual[i]).abs().cpu().numpy()
    keep=[]
    for k in np.where(passed)[0]:
        if not keep or correlation[k,keep].max()<.60:keep.append(int(k))
        if len(keep)==12:break
    print(yr,'kept',len(keep),'confirm',passed.sum())
    assert len(keep)>0
    def pretty(q):
        a,b,k=pairs[q]
        return [names[a]+' * '+names[b],names[a]+' | '+names[b],names[b]+' | '+names[a]][k]
    audit=pd.DataFrame(dict(name=[pretty(k) for k in range(len(pairs))],score=strength,sign=np.sign(mix.mean(1)),direction=scores[:,:,0].mean(1),ret=scores[:,:,1].mean(1),selected=False))
    audit.loc[short,'confirm_dir']=verify[:,0];audit.loc[short,'confirm_ret']=verify[:,1]
    audit.loc[short[keep],'selected']=True
    audit.sort_values('score',ascending=False).to_csv(R/f'search{yr}.csv',index_label='id')
    np.savez(R/f'mine{yr}.npz',center=mu,std=sd,coef=coeff[:,keep].cpu().numpy(),pairs=np.array([pairs[k] for k in short[keep]]),raw=F[:,keep].cpu().numpy(),delta=residual[:,keep].cpu().numpy(),names=[pretty(k) for k in short[keep]],direction=signed[keep],target_coef=(P@Y[i]).cpu().numpy(),labels=names)
for yr in (2020,2022,2024):
    guard();run(yr)
guard()
