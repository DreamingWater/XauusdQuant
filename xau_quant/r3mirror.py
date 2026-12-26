from .r3data import R,ROOT
import numpy as np,pandas as pd
def mirrors():
    g=pd.read_csv(R/'gap_review.csv').join(pd.read_csv(R/'gaps.csv')[['bid0','bid1','ask0','ask1']])
    g['mirror_match']=False
    g['mirror_inside']=np.nan
    g['mirror_file']=''
    for f in sorted((ROOT/'cross').glob('20??-??-??_20??-??-??.parquet')):
        l,u=f.stem.split('_')
        if not ('2016-01-01'<=l<=u<='2025-12-31'):continue
        data=g.loc[(g.start.str[:10]>=l)&(g.end.str[:10]<=u)]
        if data.empty:continue
        x=pd.read_parquet(f,columns=['timestamp','bidPrice','askPrice'])
        t=x.timestamp.values
        assert (np.diff(t)>=0).all()
        for r in data.itertuples():
            bounds=[pd.Timestamp(s).value//10**6 for s in (r.start,r.end)]
            i,j=np.searchsorted(t,bounds)
            if j>=len(t) or not np.array_equal(t[[i,j]],bounds):continue
            if np.allclose(x.bidPrice.values[[i,j]]*1000,[r.bid0,r.bid1],atol=.001,rtol=0) and np.allclose(x.askPrice.values[[i,j]]*1000,[r.ask0,r.ask1],atol=.001,rtol=0):
                g.loc[r.Index,['mirror_match','mirror_inside','mirror_file']]=[True,j-i-1,f.name]
    g.to_csv(R/'gap_evidence.csv',index=False)
    print(g.groupby(['status','mirror_match']).mirror_inside.agg(['size','sum']))
    print(g[(g.status=='unavailable')&~g.mirror_match][['start','end']].head(12))
if __name__=='__main__':mirrors()

