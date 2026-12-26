"""Development-only quote outcomes, including nine verified R3 restored quotes."""
import pandas as pd,numpy as np
from .r3correct import merge,D
from .r3data import ROOT,load,digest,endpoint,P,Q,CUT,development
R=ROOT/'r4_run'
RAW=R/'raw'
H=(15,30,60,240)
MONTHS=pd.period_range('2016-01','2025-12',freq='M')
def allowed(ix,h):
    local=ix.tz_convert('America/New_York')
    rem=(1020-local.hour*60-local.minute)%1440
    return (rem>h+1)&(ix+pd.Timedelta(minutes=h+2)<CUT)
def read(k):
    m=MONTHS[k]
    t,b,a=load(ROOT/'ticks/development'/f'{m}.parquet')
    if str(m)=='2021-03':t,b,a=merge(t,b,a)
    return t,b,a
def build():
    manifest=pd.read_csv(ROOT/'R1_QA/train_2016_2025.csv')
    hashes=pd.read_csv(P/'hashes.csv').set_index('file').sha256.to_dict()
    e=pd.read_parquet(D/'endpoints.parquet')
    development(e.index)
    assert len(manifest)==120 and e.index.is_unique
    cur=read(0);rows=[]
    for i,m in enumerate(MONTHS):
        f=ROOT/'ticks/development'/f'{m}.parquet'
        assert str(f)==manifest.file[i] and digest(f)==manifest.sha256[i]
        file=P/'inputs'/f'{m}.parquet'
        assert digest(file)==hashes[str(file.relative_to(ROOT))]
        x=pd.read_parquet(file)
        x=x.loc[(x.main_status!=4)&np.isfinite(x.iloc[:,:68]).all(axis=1)].iloc[:,:68]
        d=x.index.as_unit('ms').asi8
        nxt=read(i+1) if i<119 else None
        if nxt:
            size=nxt[0].searchsorted(d[-1]+241*60000,'right')
            cur=tuple(np.r_[u,v[:size]] for u,v in zip(cur,nxt))
        for h in H:
            z=endpoint(*cur,d,h);z.index=x.index
            if h in (15,30):
                ref=e.loc[x.index].filter(regex=('^short_' if h==15 else '^main_'))
                assert np.array_equal(z.status,ref.iloc[:,0])
                ok=z.status==0
                for c in ['entry','exit','buy','sell']:
                    assert np.allclose(z.loc[ok,c],ref.loc[ok,('short_' if h==15 else 'main_')+c],atol=1e-8,rtol=0)
            z.loc[~allowed(x.index,h),'status']=4
            z.loc[z.status!=0,['buy','sell']]=np.nan
            x=x.join(z.add_prefix(f'h{h}_'))
        rows.append(x);cur=nxt
        print(m,len(x),flush=True)
    df=pd.concat(rows)
    assert df.index.equals(e.index) and len(df)==579143
    df.to_parquet(R/'gold.parquet')
if __name__=='__main__':build()
