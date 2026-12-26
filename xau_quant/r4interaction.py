"""Diagnostic of whether recurrent silver interactions add to gold leg on same rows."""
import pandas as pd,numpy as np
from .r4data import R
from .r4mine import ranks
def run():
    d=pd.read_parquet(R/'gold.parquet',columns=['h30_buy','h30_sell','m5_momentum','m5_efficiency6'])
    d=d.join(pd.read_parquet(R/'spot.parquet',columns=['xag_vol','xag_flow']))
    rows=[]
    for year in range(2021,2026):
        ix=(d.index.year==year)&((d.index+pd.Timedelta(minutes=31)).year==year)
        for a,b in [('xag_vol','m5_momentum'),('xag_flow','m5_efficiency6')]:
            x=d.loc[ix,['h30_buy','h30_sell',a,b]].dropna()
            y=ranks(x.h30_buy-x.h30_sell)
            base=ranks(x[b])@y; combo=ranks(x[a]*x[b])@y
            rows.append(dict(year=year,silver=a,gold=b,n=len(x),base=base,combined=combo,abs_lift=abs(combo)-abs(base)))
    t=pd.DataFrame(rows)
    print(t.groupby('silver')[['base','combined','abs_lift']].mean())
    t.to_csv(R/'interaction_check.csv',index=False)
if __name__=='__main__':run()
