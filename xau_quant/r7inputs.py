import pandas as pd,numpy as np
from .r7quotes import R,ROOT,read,MONTHS,development,digest
OLD=ROOT/'r6_run'
def old(name):
    ref=pd.read_csv(OLD/'hashes.csv').set_index('path')
    f=OLD/(name+'.parquet')
    assert digest(f)==ref.at[f.relative_to(ROOT).as_posix(),'sha256']
    return pd.read_parquet(f)
def build():
    x=old('execution')
    x=x[x.book.isin(['A','B','S8'])].copy().sort_index()
    development(x.index)
    grid=pd.read_parquet(R/'grid.parquet')
    development(grid.index)
    z=x[x.entry>0]
    out=[]
    for i,m in enumerate(MONTHS):
        t,b,a=read(i)
        g=grid[(grid.index.year==m.year)&(grid.index.month==m.month)]
        ds=g.index.as_unit('ms').asi8
        # reverse check each non-empty bucket using first tick after the previous millisecond
        u=np.searchsorted(t,ds+1,'left')
        v=np.searchsorted(t,ds+60000,'right')
        assert np.array_equal(v>u,g.when.notna())
        j=u[v>u]
        assert np.array_equal(g.dropna().to_numpy(),np.column_stack([t[j],b[j],a[j]]))
        w=z[(z.entry>=t[0])&(z.entry<=t[-1])].copy()
        k=t.searchsorted(w.entry)
        assert (t[k]==w.entry).all()
        out.append(pd.DataFrame(dict(entry=t[k],eb=b[k],ea=a[k])))
    entries=pd.concat(out).drop_duplicates()
    assert entries.entry.is_unique and set(entries.entry)==set(z.entry)
    x=x.join(entries.set_index('entry'),on='entry')
    assert x.loc[x.status==0,'eb'].notna().all()
    x.to_parquet(R/'wool.parquet')
    print(len(grid),len(x),len(entries))
if __name__=='__main__':build()
