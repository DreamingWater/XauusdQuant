from guard import *
import pandas as pd,numpy as np
guard()
d=pd.read_parquet(ROOT/'micro_study/opportunities.parquet')
idx=d.index
ends=np.where((idx.to_series().diff(7)==pd.Timedelta(minutes=105)).values & (idx.hour<16))[0]
ts=idx[ends]
q=np.sign((d.b7200+d.a7200-d.b0-d.a0).values[ends])
finite=np.isfinite(q)
for k in [3600,14400]:
    finite&=d['b'+str(k)].notna().values[ends]&d['a'+str(k)].notna().values[ends]
ls=[]
for yr in [2020,2022,2024]:
    df=pd.read_csv(R/f'gp{yr}.csv')
    z=np.load(R/f'features{yr}.npz')['features'][ends].astype(float)
    x=np.column_stack([np.ones(len(z)),z[:,:25]])
    y=z[:,25:]
    disc=(ts.year<yr-2)&finite
    train=(ts.year<yr-1)&finite
    ahead=(ts.year>=yr)&(ts.year<=yr+1)&np.isfinite(q)
    signed=np.sign(df.discovery.to_numpy())
    def score(a):return np.corrcoef(a[ahead].T,q[ahead])[:-1,-1]*signed
    for label,cols in [('move',[0,1]),('base',range(26))]:
        v=x[:,cols]
        coef=np.linalg.lstsq(v[disc],y[disc],rcond=1e-5)[0]
        residual=y-v@coef
        inc=score(residual)
        raw=score(y)
        assert np.allclose(raw,pd.read_csv(R/'forward.csv').query('fold==@yr').forward,atol=.00001)
        r2=1-np.var(residual[ahead],axis=0)/np.var(y[ahead],axis=0)
        for i in range(16):
            ls.append(dict(fold=yr,remove=label,expr=df.expr[i],retained=df.keep[i],raw=raw[i],remaining=inc[i],explained=r2[i]))
out=pd.DataFrame(ls)
out.to_csv(R/'residual.csv',index=False)
print(out.groupby(['fold','remove'])[['raw','remaining','explained']].mean())
print(out.groupby('remove')[['raw','remaining','explained']].mean())
print(out[out.remove=='base'].expr.str.contains('move').sum())
guard()
