"""Post-hoc economic attribution and matched, non-overlapping signal checks."""
import numpy as np,pandas as pd
from .r4eval import ARMS,VAL,H,R,getlabels
def run():
    d=pd.read_parquet(R/'gold.parquet')
    d=d[d.index.year>=2021]
    out=[];exceptions=[];side_scores=[]
    for arm in ARMS:
        f=pd.read_parquet(R/f'{arm}_trades.parquet')
        p=pd.read_parquet(R/f'{arm}_events.parquet')
        assert p.index.equals(d.index)
        exceptions.append(f[f.status>0])
        for h in H:
            y=getlabels(d,h)
            for mode in ['tail','cal']:
                sig=p[('raw' if mode=='tail' else 'cal')+str(h)]
                s=f[(f.model==f'{arm}_{h}_{mode}')&(f.status==0)]
                if not len(s):continue
                for setname,side in [('signals',sig[(sig!=0)&(y.status==0)]),('filled',s.set_index('decision').side)]:
                    v=y.loc[side.index]
                    gross=(v.buy-v.sell)*side/2
                    cost=-(v.buy+v.sell)/2-3
                    net=gross-cost-3
                    if setname=='filled':assert np.allclose(net,s.bp)
                    out.append(dict(arm=arm,h=h,mode=mode,stage=setname,n=len(v),longs=(side>0).sum(),trading_days=v.index.normalize().nunique(),
                                    correct=(gross>0).mean(),always_long=(v.buy>v.sell).mean(),win=(net>0).mean(),gross_bp=gross.mean(),
                                    spread_bp=cost.mean(),net_bp=net.mean(),total=net.sum()))
                    for sign in [1,-1]:
                        take=side==sign
                        side_scores.append(dict(arm=arm,h=h,mode=mode,stage=setname,sign=sign,n=take.sum(),
                                correct=(gross[take]>0).mean(),gross_bp=gross[take].mean(),net_bp=net[take].mean()))
    pd.DataFrame(out).to_csv(R/'attribution.csv',index=False)
    pd.DataFrame(side_scores).to_csv(R/'direction_sides.csv',index=False)
    pd.concat(exceptions).to_csv(R/'exceptions.csv',index=False)
    print(pd.DataFrame(out).query("arm=='M' or (mode=='cal' and h==240)").round(4).to_string(index=False))
    print(pd.concat(exceptions).groupby(['decision','status']).size())
if __name__=='__main__':run()

