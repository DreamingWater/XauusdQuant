"""Post-run attribution. No parameter search and no re-selection."""
import numpy as np,pandas as pd
from .r3correct import D,R
from .r1risk import bootstrap,metrics
from .r3eval import trade
from .r3cal import P
def compare():
    p=pd.read_parquet(D/'signals.parquet')
    t=pd.read_parquet(D/'trades.parquet')
    m=pd.read_csv(D/'monthly.csv',index_col=0)
    rows=[]
    for a,b in [('R2_pool_exit','R2_pool'),('R2_pool_exit','R1_XGB'),('R2_expert_exit','R2_expert'),
                ('unfiltered','unfiltered15'),('unfiltered','unfiltered30'),('unfiltered','unfiltered_rev')]:
        diff=m[a]-m[b];l,h=bootstrap(diff)
        u=t[(t.model==a)&t.bp.notna()]
        v=t[(t.model==b)&t.bp.notna()]
        both=u.merge(v,on=['decision','side'])
        rows.append(dict(a=a,b=b,delta=diff.sum(),low=l,high=h,common=len(both),common_diff=(both.bp_x-both.bp_y).sum(),
            drop_top5=u.bp.sum()-u.bp.nlargest(5).sum(),without_gap=u.loc[u.gap!=True,'bp'].sum(),gap_bp=u.loc[u.gap==True,'bp'].sum()))
    pd.DataFrame(rows).to_csv(D/'attribution.csv',index=False)
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    print(m.groupby(m.index.str[:4]).sum()[['R2_pool_exit','R2_expert_exit','unfiltered','unfiltered30','raw']].round(2))
    print('EV range',p.loc[p.eligible,'cal'].agg(['min','max']))
    print('matched gap executions',t.loc[t.gap==True,['model','decision','minutes','bp']])
    # Fixed-time R1 does not require the missing path. Re-evaluate with restored endpoints.
    pred=pd.concat([pd.read_parquet(P/f'pred_{year}_{i:02}.parquet') for year in range(2021,2026) for i in range(1,13)])
    assert pred.index.equals(p.index)
    ref=[]
    for name in ['both','xgb']:
        l=pred[name+'_L'];s=pred[name+'_S']
        side=np.where(np.maximum(l,s)>0,np.sign(l-s),0)
        for strict in [True,False]:
            f=trade(p,side,'30',strict)
            if strict:assert np.isclose(f.bp.sum(),m['R1_main' if name=='both' else 'R1_XGB'].sum())
            ref.append(dict(model=name,strict=strict,closed=f.bp.count(),unknown=(f.status>1).sum(),net=f.bp.sum()))
    print(ref)
    pd.DataFrame(ref).to_csv(D/'R1_replay.csv',index=False)
if __name__=='__main__':compare()
