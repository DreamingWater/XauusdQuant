"""Evaluate registered policies without tuning on the evaluation months."""
import json
import pandas as pd
import numpy as np
from .r2fit import inputs,P,Q,closed,cutoff,ms
from .r1risk import select,metrics,bootstrap

def policy(d,model,gate=False,margin=False):
    l=d[model+'L'].values
    s=d[model+'S'].values
    keep=np.maximum(l,s)>(.05*d.risk.values if margin else 0)
    if gate:keep &= d.gate.values
    return np.where(keep,np.sign(l-s),0).astype(int)

def execute(d,side,fixed=False):
    if fixed:
        f=select(d,side)
        f['reason']=np.select([f.status==0,f.status==1],['time','miss'],default='unknown')
    else:
        z=pd.DataFrame(index=d.index)
        for col in ['status','entry','exit']:
            z['main_'+col]=np.where(side==1,d['L'+col],d['S'+col])
        # select expects symmetric horizons for spread diagnostics; discard that column.
        z['main_buy']=d.Lbp
        z['main_sell']=d.Sbp
        f=select(z,side)
        h=d.loc[f.decision]
        f['reason']=np.where(f.side==1,h.Lreason,h.Sreason)
    f=f.drop(columns='spread')
    h=d.loc[f.decision]
    f['state']=h.state.values
    f['risk']=h.risk.values
    f['month']=f.decision.dt.strftime('%Y-%m')
    f['duration']=(f.exit-f.entry).dt.total_seconds()/60
    f['fixed_bp']=np.where(f.side==1,h.main_buy,h.main_sell)
    f['dynamic_bp']=np.where(f.side==1,h.Lbp,h.Sbp)
    return f

def collect(end):
    df,y=inputs()
    days=pd.concat([pd.read_parquet(P/'inputs'/f'{m}.parquet',columns=['main_status']) for m in pd.period_range('2021-01',end,freq='M')])
    days=days.index[days.main_status!=4].normalize().unique()
    rows=[]
    for m in pd.period_range('2021-01',end,freq='M'):
        tag=m.strftime('%Y_%m')
        p=pd.read_parquet(Q/f'pred_{tag}.parquet')
        info=json.loads((Q/f'{tag}.json').read_text())
        a=cutoff(m.year,m.month)
        idx=y.index[(y.index>=a)&(y.index<a+pd.offsets.MonthBegin())]
        assert p.index.equals(idx) and np.isfinite(p.values).all()
        assert info['latest']<ms(a) and info['train']==closed(y,a).sum() and info['valid']==len(p)
        r=pd.read_parquet(P/f'pred_{tag}.parquet',columns=['xgb_L','xgb_S','both_L','both_S'])
        assert r.index.equals(idx)
        rows.append(p.join(r.rename(columns=lambda c:c.replace('_',''))))
    p=pd.concat(rows)
    return p.join(y).join(df.filter(regex='^main_')),days

def evaluate(end='2025-12'):
    assert '2021-03'<=end<='2025-12'
    dest=Q if end=='2025-12' else Q/'check'
    dest.mkdir(exist_ok=True)
    d,days=collect(end)
    months=days.strftime('%Y-%m').unique()
    results=[];annual=[];monthly={};groups=[];logs=[];cal=[]
    for model in ['base','pool','expert','shallow']:
        ok=(d.Lstatus==0)&(d.Sstatus==0)
        for gated in [False,True]:
            x=d[ok&d.gate] if gated else d[ok]
            l=x[model+'L'];s=x[model+'S']
            for name,mask in [('all',np.ones(len(x),bool)),('positive',np.maximum(l,s)>0),('margin',np.maximum(l,s)>.05*x.risk)]:
                actual=np.where(l>s,x.Lbp,x.Sbp)
                cal.append(dict(model=model,gated=gated,subset=name,n=int(mask.sum()),
                    forecast=np.maximum(l,s)[mask].mean(),actual=pd.Series(actual[mask]).mean(),
                    ic=(l-s)[mask].corr((x.Lbp-x.Sbp)[mask],method='spearman') if mask.sum()>2 else np.nan))
    for name,model,g,m,fixed in [
        ('R1_main','both',0,0,1),('R1_XGB','xgb',0,0,1),('R1_dynamic','xgb',0,0,0),
        ('base','base',0,0,0),('pool','pool',0,0,0),('pool_gate','pool',1,0,0),
        ('pool_margin','pool',1,1,0),('expert_raw','expert',0,0,0),('expert_gate','expert',1,0,0),
        ('primary','expert',1,1,0),('shallow','shallow',1,1,0),('primary_fixed','expert',1,1,1)]:
        side=policy(d,model,g,m)
        f=execute(d,side,fixed)
        f['model']=name;logs.append(f)
        monthly[name]=f.groupby('month').bp.sum().reindex(months,fill_value=0.)
        lo,hi=bootstrap(monthly[name])
        met=metrics(f,days)
        pos=0
        for yr in days.year.unique():
            z=metrics(f[f.decision.dt.year==yr],days[days.year==yr])
            annual.append(dict(model=name,year=yr,**z));pos+=int(z['net_bp']>0)
        for c in ['state','side','reason']:
            for k,w in f.groupby(c):
                groups.append(dict(model=name,group=c,value=k,duration=w.duration.mean(),**metrics(w,days)))
        net=met['net_bp'];n=met['closed']
        passed=bool(n>=300 and pos>=4 and met['pf']>=1.2 and lo>0 and net-3*n>0 and met['unknown']==0)
        h=f.dropna(subset=['fixed_bp','dynamic_bp'])
        results.append(dict(model=name,requests=np.count_nonzero(side),**met,positive_years=pos,low=lo,high=hi,
            no_fee=net+3*n,double_fee=net-3*n,matched=len(h),exit_delta=(h.dynamic_bp-h.fixed_bp).sum(),
            duration=f.duration.mean(),passed=passed))
    monthly=pd.DataFrame(monthly)
    if dest==Q:
        r=pd.read_csv(P/'monthly.csv',index_col=0)
        assert monthly.index.equals(r.index)
        assert np.allclose(monthly[['R1_main','R1_XGB']],r[['both','xgb']])
    delta=[]
    for key in monthly:
        change=monthly.primary-monthly[key]
        l,h=bootstrap(change)
        delta.append(dict(against=key,net=change.sum(),low=l,high=h,months_up=(change>0).sum()))
    monthly.to_csv(dest/'monthly.csv')
    for name,rows in [('results',results),('annual',annual),('segments',groups),('calibration',cal),('paired',delta)]:
        pd.DataFrame(rows).to_csv(dest/(name+'.csv'),index=False)
    pd.concat(logs,ignore_index=True).to_parquet(dest/'trades.parquet')
    d.groupby([d.index.year,'state']).agg(candidates=('gate','size'),eligible=('gate','sum'),risk=('risk','mean'),
        mean_long=('Lbp','mean'),mean_short=('Sbp','mean')).to_csv(dest/'coverage.csv')
    print(len(d),d.gate.sum(),sum(map(len,logs)))
if __name__=='__main__':evaluate()
