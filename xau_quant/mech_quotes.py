"""Read only verified 2016-2025 quote months, sample decision and delayed entry."""
from .r4data import ROOT,MONTHS,read,digest,development
from .r7quotes import snap
import pandas as pd,numpy as np
R=ROOT/'mechanism_run'
def build():
    manifest=pd.read_csv(ROOT/'R1_QA/train_2016_2025.csv')
    f=ROOT/'r7_run/grid.parquet'
    assert digest(f)=='5bcd0e4bbac2fe81eb5eaaa8cd279803d8cf3ffe43902e3ee3727856d63da192'
    grid=pd.read_parquet(f)
    development(grid.index)
    frames=[]
    for k,m in enumerate(MONTHS):
        file=ROOT/'ticks/development'/f'{m}.parquet'
        assert str(file)==manifest.file[k] and digest(file)==manifest.sha256[k]
        t,b,a=read(k)
        g=grid[(grid.index.year==m.year)&(grid.index.month==m.month)]
        d=g.index.as_unit('ms').asi8
        j=t.searchsorted(d+1)
        ok=j<t.searchsorted(d+60000,'right')
        assert np.array_equal(g.when.notna(),ok)
        assert np.array_equal(g.dropna().values,np.c_[t[j[ok]],b[j[ok]],a[j[ok]]])
        ix=g.index[(g.index.minute%15==0)&(g.index.hour<=15)]
        late=snap(t,b,a,ix.as_unit('ms').asi8+30000)
        late.index=ix
        frames.append(late)
        if k%12==11:print(m,flush=True)
    z=pd.concat(frames)
    development(z.index)
    z.to_parquet(R/'delay.parquet')
    print(len(grid),'grid quotes or misses checked',len(z),'delayed slots')
if __name__=='__main__':build()
