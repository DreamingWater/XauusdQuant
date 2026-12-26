"""Recreate R4 with original cutoffs, then change only the event clock and its calibration."""
import pandas as pd,numpy as np
from .r5data import R,PRIOR,schedule,record,allowed
from .r4eval import gate,readpred,VAL,days,getlabels,cutoff,thresholds,make_side,trainmask
from .r1risk import select,metrics,bootstrap
def replay():
    d=record(PRIOR/'gold.parquet')
    d=d.loc[d.index.year>=2019]
    v=d.index.year>=2021
    ref=pd.read_csv(PRIOR/'results.csv').set_index('model')
    clock=days()
    report=[];windows=[]
    for arm in ['M','D']:
        p=readpred(arm,d.index)
        score=(p.b240-p.s240).values
        y=getlabels(d,240)
        permitted=gate(d)&allowed(d.index,240)
        e=record(PRIOR/(arm+'_events.parquet'))
        raw=e.raw240.values
        approved=e.cal240.values
        assert e.index.equals(d.index[v])
        kept=schedule(e.index,raw!=0,240,y.status.values[v])
        recon=np.zeros(len(e),int)
        old_clock=np.zeros(len(e),int)
        for m in VAL:
            a=cutoff(m.year,m.month)
            tr=(d.index>=a-pd.DateOffset(months=24))&permitted&trainmask(y,a,240)
            th=thresholds(score,y,tr)
            # Use same historical cutoffs, then thin chronologically before computing the EV gate.
            history=(d.index>=a-pd.DateOffset(months=24))&(d.index+pd.Timedelta(minutes=241)<a)&permitted
            candidates,_=make_side(score,history,th)
            hist=schedule(d.index,candidates!=0,240,y.status.values)
            b=th.copy()
            for k,s in [('buy',1),('sell',-1)]:
                outcomes=y[k].values[tr&hist&(candidates==s)]
                b[k+'_n']=len(outcomes)
                b[k+'_ev']=(outcomes.sum()-300)/(len(outcomes)+100)
                windows.append(dict(arm=arm,month=str(m),side=s,n=th[k+'_n'],independent_n=len(outcomes),
                    before=th[k+'_ev'],after=b[k+'_ev']))
            ix=(e.index>=a)&(e.index<a+pd.offsets.MonthBegin())
            r,s=make_side(score[v][ix],permitted[v][ix],th)
            assert np.array_equal(raw[ix],r) and np.array_equal(approved[ix],s)
            _,new=make_side(score[v][ix],permitted[v][ix],b)
            recon[ix]=new
            old_clock[ix]=s
        for k,s in [('tail',raw),('cal',approved),('locked',old_clock*kept),('recalibrated',recon*kept)]:
            f=select(y.loc[v].add_prefix('main_'),s)
            if k in ['tail','cal']:
                assert np.isclose(f.bp.sum(),ref.loc[f'{arm}_240_{k}','net_bp'])
            else:assert len(f)==np.count_nonzero(s)
            report.append(dict(arm=arm,policy=k,requested=int(np.count_nonzero(s)),**metrics(f,clock)))
    pd.DataFrame(report).to_csv(R/'r4_replay.csv',index=False)
    pd.DataFrame(windows).to_csv(R/'r4_thresholds.csv',index=False)
    print(pd.DataFrame(report)[['arm','policy','requested','closed','net_bp']])
    print(pd.DataFrame(windows).groupby('arm')[['n','independent_n','before','after']].median())
if __name__=='__main__':replay()
