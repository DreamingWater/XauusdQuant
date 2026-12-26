"""Post-fit diagnostics. No threshold search."""
import numpy as np,pandas as pd
from .r5fit import R,GROUPS,closed,cutoff,dataset
from .r5eval import VAL
from .r1risk import bootstrap
def diagnostics():
    baselines=[];score=[];results=[]
    for name,h in GROUPS.items():
        y=dataset(name);y=y[y.keep]
        p=pd.read_parquet(R/f'{name}_decisions.parquet')
        for m in VAL:
            a=cutoff(m.year,m.month)
            mask=closed(y,a,h)&(y.index>=a-pd.DateOffset(months=24))
            d=p.loc[(p.index>=a)&(p.index<a+pd.offsets.MonthBegin())&(p.status==0)]
            for s in ('buy','sell'):
                r=(y[s]/y.risk).values[mask]
                actual=d[s]/d.risk
                win=(actual>0).astype(float)
                for k in ('history','model'):
                    pred={q:d[s+'_q'+str(q)] if k=='model' else np.quantile(r,q/100) for q in [10,50,90]}
                    pr=d[s+'_win'] if k=='model' else (r>0).mean()
                    val=d[s+'_ev'] if k=='model' else r.mean()
                    qloss=np.mean([np.maximum((q/100)*(actual-v),(q/100-1)*(actual-v))*d.risk for q,v in pred.items()])
                    baselines.append(dict(name=name,month=str(m),side=s,source=k,n=len(d),
                        brier=np.mean((win-pr)**2),coverage=np.mean((actual>=pred[10])&(actual<=pred[90])),
                        qloss=qloss,width=np.mean((pred[90]-pred[10])*d.risk),
                        mae=np.mean(np.abs((val-actual)*d.risk))))
        d=p[p.status==0].copy()
        d['r4_net']=d.buy-d.sell
        for s in ['buy','sell']:
            d[s+'_value']=d[s+'_ev']*d.risk
        d['edge']=d[['buy_value','sell_value']].max(axis=1)
        d['observed']=np.where(d.side>0,d.buy,d.sell)
        d['mid_move']=d.r4_net*d.side/2
        d['spread']=-(d.buy+d.sell)/2-3
        assert np.allclose(d.observed,d.mid_move-d.spread-3)
        for b,g in d.groupby(pd.qcut(d.edge,10,labels=False,duplicates='drop')):
            score.append(dict(name=name,decile=b+1,n=len(g),avg_pred=g.edge.mean(),actual=g.observed.mean(),
                hit=(g.mid_move>0).mean(),win=(g.observed>0).mean()))
        results.append(dict(name=name,n=len(d),mean_ev=d.edge.mean(),max_ev=d.edge.max(),min_ev=d.edge.min(),
            net=d.observed.mean(),gross=d.mid_move.mean(),spread=d.spread.mean(),positive=(d.edge>0).sum(),
            risk_ok=(np.where(d.side>0,d.buy_q10,d.sell_q10)>=-2).sum(),primary=(d.primary!=0).sum()))
    z=pd.DataFrame(baselines)
    z.to_csv(R/'benchmark_monthly.csv',index=False)
    rows=[]
    for (name,k),g in z.groupby(['name','source']):
        rows.append(dict(name=name,source=k,**{col:np.average(g[col],weights=g.n) for col in ['brier','coverage','qloss','width','mae']}))
    pd.DataFrame(rows).to_csv(R/'benchmark.csv',index=False)
    pd.DataFrame(score).to_csv(R/'deciles.csv',index=False)
    pd.DataFrame(results).to_csv(R/'decomposition.csv',index=False)
    for metric in ['qloss','brier']:
        w=z.groupby(['name','month','source'])[metric].mean().unstack()
        delta=(w.model-w.history).loc['event60']
        print(metric,delta.mean(),bootstrap(delta/len(delta)))
if __name__=='__main__':diagnostics()
