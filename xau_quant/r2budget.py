"""Diagnostic only. Same training scores and new target for both search budgets."""
import ast
import pandas as pd
import numpy as np
from .r2fit import inputs,closed,cutoff,rank_ic,FormulaPool,Q
def compare():
    d,y=inputs()
    x=d.iloc[:,:68]
    target=y[['Lbp','Sbp']].values.astype('f4')
    z=target[:,0]-target[:,1]
    pool=FormulaPool()
    rows=[]
    for year in range(2021,2026):
        ids=np.flatnonzero(closed(y,cutoff(year)))
        sub=np.sort(np.random.default_rng(17).choice(ids,min(35000,len(ids)),replace=False))
        train=x.iloc[sub]
        valid=closed(y,cutoff(year+1))&(x.index.year==year)
        ev=x.loc[valid]
        f=pd.read_csv(Q/f'mining_{year-1}.csv')
        for n in [128,512]:
            selected=[]
            for r in f.head(n).sort_values('score',ascending=False,kind='stable').itertuples():
                spec=ast.literal_eval(r.spec)
                v=pool.compute(train,spec).values
                if np.ptp(v)==0 or any(abs(np.corrcoef(v,w)[0,1])>=.90 for w in selected):continue
                selected.append(v)
                ic=rank_ic(pool.compute(ev,spec).values,z[valid])
                if n==512:assert r.selected and np.isclose(ic,r.validation)
                rows.append(dict(year=year,budget=n,position=len(selected),formula=r.spec,train=r.ic,valid=ic,aligned=ic*np.sign(r.ic)))
                if len(selected)==16:break
    f=pd.DataFrame(rows)
    f.to_csv(Q/'budget.csv',index=False)
    for k in [8,16]:
        print(k,f[f.position<=k].groupby('budget').aligned.agg(['mean','median',lambda x:(x>0).sum()]))
if __name__=='__main__':compare()
