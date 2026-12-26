"""At each five-minute boundary + 1s, cache only the first executable tick in 60s."""
from .r4data import ROOT,MONTHS,read,digest,development
import numpy as np,pandas as pd
R=ROOT/'r7_run'
def snap(t,b,a,d):
    i=t.searchsorted(d,'right')
    k=i.clip(max=len(t)-1)
    valid=(i<len(t))&(t[k]-d<=60000)
    assert (t[k[valid]]>d[valid]).all()
    assert (t[k[valid&(k>0)]-1]<=d[valid&(k>0)]).all()
    return pd.DataFrame(dict(when=t[k],bid=b[k],ask=a[k])).where(valid[:,None].repeat(3,axis=1))
def build():
    ref=pd.read_csv(ROOT/'R1_QA/train_2016_2025.csv')
    frames=[]
    for i,m in enumerate(MONTHS):
        f=ROOT/'ticks/development'/f'{m}.parquet'
        assert str(f)==ref.file[i] and digest(f)==ref.sha256[i]
        ix=pd.date_range(m.start_time,(m+1).start_time,freq='5min',tz='UTC',inclusive='left')+pd.Timedelta(seconds=1)
        x=snap(*read(i),ix.as_unit('ms').asi8)
        x.index=ix
        assert (x.dropna().ask>=x.dropna().bid).all()
        frames.append(x)
        if i%12==11:print(m,flush=True)
    y=pd.concat(frames)
    development(y.index)
    y.to_parquet(R/'grid.parquet')
if __name__=='__main__':build()
