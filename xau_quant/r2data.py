"""Executable, side-specific, volatility-scaled barriers on development quotes."""
import numpy as np
import pandas as pd
from .r1data import P,ROOT,load,digest
from .data import development,CUT
Q=ROOT/'r2_run'

def paths(t,b,a,d,risk):
    n=len(t)
    i=t.searchsorted(d,'right')
    j=t.searchsorted(d+1800000,'right')
    gaps=np.r_[np.flatnonzero(np.diff(t)>120000)+1,n]
    stop=gaps[gaps.searchsorted(i,'right')]
    out={}
    for side,entry,exit_,tag in [(1,a,b,'L'),(-1,b,a,'S')]:
        rows=[]
        for m,(k,end,limit) in enumerate(zip(i,j,stop)):
            if k>=n or t[k]-d[m]>60000:
                rows.append((1,0,0,np.nan,'miss'));continue
            mid=(a[k]+b[k])/2
            dist=risk[m]*mid/10000
            move=(exit_[k+1:min(end,limit)]-entry[k])*side
            hits=np.flatnonzero((move<=-dist)|(move>=1.6*dist))
            if len(hits):
                h=hits[0]
                when=t[k+1+h]
                z=t.searchsorted(when,'right')
                reason='tp' if move[h]>0 else 'sl'
            else:
                when=d[m]+1800000
                z=end
                reason='time'
            if z>=n or z>=limit or t[z]-when>60000:
                rows.append((3 if limit<n and z>=limit else 2,t[k],0,np.nan,'unknown'))
            else:
                rows.append((0,t[k],t[z],side*(exit_[z]-entry[k])*10000/mid-3,reason))
        for col,v in zip(['status','entry','exit','bp','reason'],zip(*rows)):
            out[tag+col]=v
    return pd.DataFrame(out)

def build():
    files=pd.read_csv(ROOT/'R1_QA/train_2016_2025.csv')
    months=pd.period_range('2016-01','2025-12',freq='M')
    assert len(files)==120
    hashes=pd.read_csv(P/'hashes.csv').set_index('file').sha256.to_dict()
    def read(k):
        f=ROOT/'ticks/development'/f'{months[k]}.parquet'
        assert str(f)==files.file[k] and digest(f)==files.sha256[k]
        t,b,a=load(f)
        assert len(t)==files.rows[k] and months[k].start_time.value//10**6<=t[0]<=t[-1]<(months[k]+1).start_time.value//10**6
        return t,b,a
    current=read(0)
    for k,m in enumerate(months):
        f=P/'inputs'/f'{m}.parquet'
        assert digest(f)==hashes[str(f.relative_to(ROOT))]
        x=pd.read_parquet(f)
        development(x.index)
        x=x.loc[(x.main_status!=4)&np.isfinite(x.iloc[:,:68]).all(axis=1)]
        d=x.index.as_unit('ms').asi8
        assert (d+1920000<CUT.value//10**6).all()
        nxt=read(k+1) if k<119 else None
        if nxt:
            size=nxt[0].searchsorted(d[-1]+1920000,'right')
            current=tuple(np.concatenate([u,v[:size]]) for u,v in zip(current,nxt))
        risk=(x.m5_risk12*np.sqrt(6)).clip(6,60)
        y=paths(*current,d,risk.values)
        y.index=x.index
        y['risk']=risk
        y['gate']=(risk>=8)&(x.m5_spread_bp<=.15*risk)&((x.m5_efficiency6.abs()>=.45)|(x.m5_return_bp.abs()>=x.m5_risk12))
        for tag,ref in [('L','main_buy'),('S','main_sell')]:
            ok=y[tag+'reason']=='time'
            assert np.allclose(y.loc[ok,tag+'bp'],x.loc[ok,ref])
            ok=y[tag+'status']!=1
            assert (y.loc[ok,tag+'entry']==x.loc[ok,'main_entry']).all()
        y.to_parquet(Q/'labels'/f'{m}.parquet')
        print(m,len(y),flush=True)
        current=nxt
if __name__=='__main__':build()
