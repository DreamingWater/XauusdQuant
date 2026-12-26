"""Matched direction comparisons, pooling by month to reduce event dependence."""
import pandas as pd,numpy as np
from sklearn.metrics import roc_auc_score
from .r5data import R,PRIOR
from .r4eval import VAL
from .r1risk import bootstrap
def compare():
    d=pd.read_parquet(R/'event60_decisions.parquet')
    other=pd.read_parquet(R/'overlap60_decisions.parquet')
    old=pd.concat([pd.read_parquet(PRIOR/f'M_{m}.parquet',columns=['b60','s60']) for m in VAL])
    assert d.index.equals(other.index)
    s=pd.DataFrame({'nonoverlap':d.buy_ev-d.sell_ev,'overlap':other.buy_ev-other.sell_ev,
                'R4':(old.b60-old.s60).reindex(d.index),'actual':d.buy-d.sell})
    s=s[d.status==0]
    assert s.notna().all().all()
    rows=[]
    for month,g in s.groupby(s.index.strftime('%Y-%m')):
        for col in ('nonoverlap','overlap','R4'):
            rows.append(dict(month=month,name=col,n=len(g),auc=roc_auc_score(g.actual>0,g[col]),
                            hit=((g.actual>0)==(g[col]>0)).mean(),base=(g.actual>0).mean()))
    df=pd.DataFrame(rows)
    df.to_csv(R/'matched_months.csv',index=False)
    for c in ['auc','hit']:
        z=df.pivot(index='month',columns='name',values=c)
        for key in ('overlap','R4'):
            a=z.nonoverlap-z[key]
            print(c,key,a.mean(),bootstrap(a/len(a)),(a>0).sum())
    print('all',[(k,roc_auc_score(s.actual>0,s[k])) for k in ['nonoverlap','overlap','R4']])
if __name__=='__main__':compare()
