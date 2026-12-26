"""Scheduled executions on development ticks only. Never infer an intragap path."""
import numpy as np,pandas as pd
from .r1data import ROOT,P,load,digest,development,CUT
from .r2data import Q
R=ROOT/'r3_run'
def endpoint(t,b,a,d,h):
    i=t.searchsorted(d,'right')
    j=t.searchsorted(d+h*60000,'right')
    k=i.clip(max=len(t)-1);l=j.clip(max=len(t)-1)
    wait=t[l]-d-h*60000
    status=np.select([(i>=len(t))|(t[k]-d>60000),(j>=len(t))|(wait>60000)],[1,2],0)
    gaps=np.flatnonzero(np.diff(t)>120000)+1
    gap=gaps.searchsorted(j,'right')!=gaps.searchsorted(i,'right')
    mid=(a[k].astype(float)+b[k])/2
    return pd.DataFrame(dict(status=status,entry=t[k],exit=t[l],gap=gap,wait=wait,
        buy=np.where(status==0,(b[l]-a[k])*10000/mid-3,np.nan),
        sell=np.where(status==0,(b[k]-a[l])*10000/mid-3,np.nan)))
def build():
    manifest=pd.read_csv(ROOT/'R1_QA/train_2016_2025.csv')
    hashes=pd.read_csv(P/'hashes.csv').set_index('file').sha256.to_dict()
    qh=pd.read_csv(Q/'hashes.csv').set_index('file').sha256.to_dict()
    months=pd.period_range('2016-01','2025-12',freq='M')
    def read(m):
        f=ROOT/'ticks/development'/f'{months[m]}.parquet'
        assert str(f)==manifest.file[m] and digest(f)==manifest.sha256[m]
        return load(f)
    cur=read(0);rows=[];gaps=[]
    for k,m in enumerate(months):
        f=P/'inputs'/f'{m}.parquet'
        assert hashes[str(f.relative_to(ROOT))]==digest(f)
        for g in [Q/'labels'/f'{m}.parquet']+([Q/f'pred_{m.strftime("%Y_%m")}.parquet'] if m.year>=2021 else []):
            assert qh[str(g.relative_to(ROOT))]==digest(g)
        x=pd.read_parquet(f)
        development(x.index)
        x=x.loc[(x.main_status!=4)&np.isfinite(x.iloc[:,:68]).all(axis=1)]
        d=x.index.as_unit('ms').asi8
        nxt=read(k+1) if k<119 else None
        if nxt:
            size=nxt[0].searchsorted(d[-1]+1860000,'right')
            cur=tuple(np.r_[u,v[:size]] for u,v in zip(cur,nxt))
        t,b,a=cur
        for i in np.flatnonzero(np.diff(t)>120000):
            if t[i+1]-t[i]<3600000:gaps.append([t[i],t[i+1],b[i],a[i],b[i+1],a[i+1]])
        frames=[]
        for h,key in [(15,'short'),(30,'main')]:
            p=endpoint(*cur,d,h);p.index=x.index
            ok=x[key+'_status']==0
            assert np.array_equal(ok,(p.status==0)&~p.gap)
            for c in ['buy','sell','entry','exit']:
                assert np.allclose(p.loc[ok,c],x.loc[ok,key+'_'+c],rtol=0,atol=1e-9)
            frames.append(p.add_prefix(key+'_'))
        rows.append(pd.concat(frames,axis=1))
        cur=nxt
        print(m,len(x),flush=True)
    y=pd.concat(rows)
    assert len(y)==579143 and y.index.is_unique and y.main_exit.max()<CUT.value//10**6
    y.to_parquet(R/'endpoints.parquet')
    z=pd.DataFrame(gaps,columns=['start','end','bid0','ask0','bid1','ask1']).drop_duplicates()
    z['seconds']=(z.end-z.start)/1000
    for c in ['start','end']:z[c]=pd.to_datetime(z[c],unit='ms',utc=True)
    z.to_csv(R/'gaps.csv',index=False)
if __name__=='__main__':build()
