"""Month-matched directional lift; correlations are descriptive, not PnL."""
import pandas as pd,numpy as np
from sklearn.metrics import roc_auc_score
from .r4eval import ARMS,VAL,R,H,getlabels,bootstrap
def compare(arms=ARMS):
    d=pd.read_parquet(R/'gold.parquet')
    d=d.loc[d.index.year>=2021]
    stats=[];dif=[]
    periods=d.index.strftime('%Y-%m')
    for m in VAL:
        tag=str(m)
        sub=d.loc[periods==tag]
        for a in arms:
            p=pd.read_parquet(R/f'{a}_{m}.parquet')
            assert p.index.equals(sub.index)
            for h in H:
                y=getlabels(sub,h)
                ok=y.status==0
                delta=y.buy[ok]-y.sell[ok]
                score=(p[f'b{h}']-p[f's{h}'])[ok]
                stats.append(dict(month=tag,h=h,arm=a,n=len(score),auc=roc_auc_score(delta>0,score),ic=delta.corr(score,method='spearman'),
                                  accuracy=np.mean((delta>0)==(score>0)),long_hit=(delta>0).mean()))
    z=pd.DataFrame(stats)
    z.to_csv(R/'monthly_direction.csv',index=False)
    for h in H:
        for metric in ['auc','accuracy','ic']:
            g=z[z.h==h].pivot(index='month',columns='arm',values=metric)
            for a,b in [('D','G'),('S','D'),('M','S'),('M','G')]:
                if a not in arms:continue
                x=g[a]-g[b]
                lo,hi=bootstrap(x/len(x))
                dif.append(dict(h=h,metric=metric,change=a+'-'+b,mean=x.mean(),low=lo,high=hi,months_up=(x>0).sum()))
    pd.DataFrame(dif).to_csv(R/'direction_delta.csv',index=False)
if __name__=='__main__':compare()
