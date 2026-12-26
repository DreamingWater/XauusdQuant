"""Model-level diagnostics with and without single-position execution."""
import pandas as pd,numpy as np
from sklearn.metrics import roc_auc_score,brier_score_loss
from .r3cal import R,timing,result
def summary(f):
    return dict(n=len(f),actual=f.actual.mean(),raw=f.raw.mean(),cal=f.cal.mean(),
        raw_bias=(f.raw-f.actual).mean(),cal_bias=(f.cal-f.actual).mean(),
        raw_mae=(f.raw-f.actual).abs().mean(),cal_mae=(f.cal-f.actual).abs().mean(),
        raw_rmse=np.sqrt(((f.raw-f.actual)**2).mean()),cal_rmse=np.sqrt(((f.cal-f.actual)**2).mean()))
def stats(p):
    ok=(p.main_status==0)&(p.short_status==0)
    bins=[];stages=[]
    for name,mask in [('all',ok),('gate',p.gate),('opportunity',p.gate&p.quality),('eligible',p.eligible),
                      ('raw_positive',p.eligible&(p.raw>0)),('primary',p.eligible&(p.cal>0))]:
        x=p[ok&mask]
        fixed=result(x,x.side,False)
        delta=x.actual-fixed
        long=x.main_buy>x.main_sell
        opp=np.maximum(x.main_buy,x.main_sell)>.25*x.risk
        def auc(t,v):return roc_auc_score(t,v) if t.nunique()==2 else np.nan
        row=dict(group=name,total=mask.sum(),**summary(x),fixed=fixed.mean() if len(x) else np.nan,
            raw_bias_fixed=(x.raw-fixed).mean(),exit_gain=delta.mean(),early=x.early.mean(),
            opportunity_rate=opp.mean(),opp_auc=auc(opp,x.opportunity),up_auc=auc(long,x.up),
            up_acc=((x.side>0)==long).mean(),opportunity_brier=brier_score_loss(opp,x.opportunity) if len(x) else np.nan)
        stages.append(row)
        if len(x)>100:
            for key,g in x.groupby(pd.qcut(x.cal,10,labels=False,duplicates='drop')):
                bins.append(dict(group=name,decile=key+1,**summary(g)))
    pd.DataFrame(stages).to_csv(R/'stages.csv',index=False)
    pd.DataFrame(bins).to_csv(R/'deciles.csv',index=False)
    old=pd.read_csv(R/'R2_bias.csv')
    pd.DataFrame([dict(model=k,**summary(g)) for k,g in old.groupby('model')]).to_csv(R/'R2_summary.csv',index=False)
    future=p[['remainL','remainS']].reindex(p.index+pd.Timedelta(minutes=15)).values
    z=[]
    for s,tag in enumerate(['buy','sell']):
        actual=(p['main_'+tag]-p['short_'+tag]).values
        pred=future[:,s]
        valid=np.isfinite(actual)&np.isfinite(pred)
        a,b=actual[valid],pred[valid]
        z.append(dict(side=tag,n=len(a),mae=np.mean(abs(a-b)),flat_mae=np.mean(abs(a)),corr=np.corrcoef(a,b)[0,1],
            hit=np.mean((a>0)==(b>0)),mean_hold_advantage=a.mean(),mean_exit_effect=np.where(b<0,-a,0).mean()))
    pd.DataFrame(z).to_csv(R/'exit.csv',index=False)
if __name__=='__main__':stats(pd.read_parquet(R/'signals.parquet'))
