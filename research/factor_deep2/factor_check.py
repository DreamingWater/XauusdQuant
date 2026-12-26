from guard import *
import pandas as pd,numpy as np,json
guard()
d=pd.read_parquet(ROOT/'micro_study/opportunities.parquet')
idx=d.index
ends=np.where((idx.to_series().diff(7)==pd.Timedelta(minutes=105)).values & (idx.hour<16))[0]
ts=idx[ends]
q=np.sign(((d.b7200+d.a7200)/(d.b0+d.a0)-1).values[ends])
cols='move Eret Jret Xret ti10 ti60 ti300 eff asym last peak'.split()
f=d[cols].copy()
for k in ['n10','n60','n300','age','gap']:f['log'+k]=np.log1p(d[k])
f['surge']=np.log((d.n60+1)*5/(d.n300+1))
f['recovery']=d.peak-d['last']
f['divergence']=d.Xret-d.move
f['accel']=d.ti10-d.ti300
f['abs_move']=d.move.abs()
f['hour_sin']=np.sin(idx.hour*np.pi/12)
f['hour_cos']=np.cos(idx.hour*np.pi/12)
f['weekday']=idx.dayofweek
f['missing']=f.isna().sum(axis=1)
base=f.to_numpy(dtype=np.float32)
def calc(tree,x):
    if isinstance(tree,int):return x[:,tree]
    op=tree[0];a=calc(tree[1],x)
    if len(tree)==2:
        return dict(slog=lambda:np.sign(a)*np.log1p(abs(a)),tanh=lambda:np.tanh(a),abs=lambda:abs(a))[op]()
    b=calc(tree[2],x)
    return np.clip(dict(add=lambda:a+b,sub=lambda:a-b,mul=lambda:a*b,div=lambda:a/(1+abs(b)),max=lambda:np.maximum(a,b),min=lambda:np.minimum(a,b))[op](),-10,10)
result=[];ann=[]
for yr in [2020,2022,2024]:
    v=np.load(R/f'features{yr}.npz')
    df=pd.read_csv(R/f'gp{yr}.csv')
    trees=json.loads((R/f'trees{yr}.json').read_text())
    X=np.nan_to_num((base-v['mu'])/v['sd']).clip(-5,5)
    assert np.allclose(X,v['features'][:,:25])
    out=np.stack([calc(a,X) for a in trees],axis=1)
    Z=((out-v['em'])/v['es']).clip(-5,5)
    err=np.max(abs(Z-v['features'][:,25:]))
    print(yr,err)
    assert err<.001
    def ic(mask):
        ok=mask&np.isfinite(q)
        return np.corrcoef(Z[ends[ok]].T,q[ok])[:-1,-1]*np.sign(df.discovery.to_numpy())
    for year in [yr-1,yr,yr+1]:
        for j,val in enumerate(ic(ts.year==year)):ann.append(dict(fold=yr,year=year,expr=df.expr[j],keep=df.keep[j],signed=val))
    df['fold']=yr;df['forward']=ic((ts.year==yr)|(ts.year==yr+1))
    df['same']=df.forward>0
    assert ((df.half1>0)&(df.half2>0)&(df.confirm>0)).equals(df.keep)
    result.append(df)
z=pd.concat(result)
z.to_csv(R/'forward.csv',index=False)
pd.DataFrame(ann).to_csv(R/'factor_year.csv',index=False)
print(z.groupby(['fold','keep']).forward.agg(['mean','count']))
print(z.groupby('keep')[['same','forward']].mean())
guard()
