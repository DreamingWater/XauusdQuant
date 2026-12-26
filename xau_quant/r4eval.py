"""OOF tail calibration, causal signal filtering and matched controls."""
import json
import numpy as np,pandas as pd
from sklearn.metrics import roc_auc_score,brier_score_loss
from .r4fit import R,H,trainmask,getlabels,cutoff,ms
from .r4data import MONTHS,Q,P
from .r1risk import select,bootstrap,metrics
ARMS='GDSM'
VAL=MONTHS[60:]
HIST=MONTHS[36:]
def gate(d):
    risk=(d.m5_risk12*np.sqrt(6)).clip(6,60)
    return ((risk>=8)&(d.m5_spread_bp<=.15*risk)&((d.m5_efficiency6.abs()>=.45)|(d.m5_return_bp.abs()>=d.m5_risk12))).values
def thresholds(score,y,mask):
    assert mask.sum()>=500 and np.isfinite(score[mask]).all()
    lo,hi=np.quantile(score[mask],[.025,.975])
    lo=min(lo,0.);hi=max(hi,0.)
    x=dict(lo=lo,hi=hi,n=int(mask.sum()),latest=int(y.exit.values[mask].max()))
    for key,cond in [('buy',score>hi),('sell',score<lo)]:
        v=y[key].values[mask&cond]
        assert np.isfinite(v).all()
        x[key+'_n']=len(v)
        x[key+'_ev']=(v.sum()-300)/(len(v)+100)
    return x
def make_side(score,eligible,x):
    side=np.where(eligible,np.where(score>x['hi'],1,np.where(score<x['lo'],-1,0)),0)
    good=np.where(side>0,x['buy_n']>=100 and x['buy_ev']>0,x['sell_n']>=100 and x['sell_ev']>0)
    return side,np.where(good,side,0)
def readpred(arm,idx):
    out=[]
    for m in HIST:
        tag=f'{arm}_{m}'
        a=cutoff(m.year,m.month)
        p=pd.read_parquet(R/(tag+'.parquet'))
        log=json.loads((R/(tag+'.json')).read_text())
        assert all(u['latest']<ms(a) and u['test']==len(p) for u in log.values())
        out.append(p)
    p=pd.concat(out)
    assert p.index.equals(idx) and np.isfinite(p.values).all() and ((p.values>=0)&(p.values<=1)).all()
    return p
def calibrate(y,p,h,allowed):
    score=(p[f'b{h}']-p[f's{h}']).values
    requests=np.zeros(len(p),dtype='i1');orders=requests.copy()
    logs=[]
    for m in VAL:
        a=cutoff(m.year,m.month)
        use=trainmask(y,a,h)&(y.index>=a-pd.DateOffset(months=24))&allowed
        x=thresholds(score,y,use)
        assert x['latest']<ms(a)
        ev=(y.index>=a)&(y.index<a+pd.offsets.MonthBegin())
        requests[ev],orders[ev]=make_side(score[ev],allowed[ev],x)
        logs.append(dict(month=str(m),**x))
    final=thresholds(score,y,trainmask(y,cutoff(2026),h)&(y.index>=cutoff(2024))&allowed)
    return requests,orders,logs,final
def skill(y,p,h,mask):
    s=p[f'b{h}']-p[f's{h}']
    target=y.buy-y.sell
    win=target[mask]>0
    return dict(n=int(mask.sum()),auc=roc_auc_score(win,s[mask]),ic=s[mask].corr(target[mask],method='spearman'),
        accuracy=np.mean((s[mask]>0)==win),always_long=win.mean(),long_share=(s[mask]>0).mean(),
        auc_buy=roc_auc_score(y.buy[mask]>0,p[f'b{h}'][mask]),auc_sell=roc_auc_score(y.sell[mask]>0,p[f's{h}'][mask]),
        brier_buy=brier_score_loss(y.buy[mask]>0,p[f'b{h}'][mask]),brier_sell=brier_score_loss(y.sell[mask]>0,p[f's{h}'][mask]))
def days():
    a=pd.concat([pd.read_parquet(P/'inputs'/f'{m}.parquet',columns=['main_status']) for m in VAL])
    return a.index[a.main_status!=4].normalize().unique()
def evaluate(arm):
    d=pd.read_parquet(R/'gold.parquet')
    d=d.loc[d.index.year>=2019]
    p=readpred(arm,d.index)
    v=d.index.year>=2021
    active=gate(d)
    events=pd.DataFrame(index=p.index[v])
    clock=days()
    results=[];annual=[];risk=[];monthly={};logs=[];segments=[];trades=[];archive={}
    for h in H:
        y=getlabels(d,h)
        eligible=active&(y.status.values!=4)
        raw,cal,records,archive[h]=calibrate(y,p,h,eligible)
        logs.extend(dict(h=h,**row) for row in records)
        events[f'raw{h}']=raw[v];events[f'cal{h}']=cal[v]
        ok=v&(y.status.values==0)
        for key,mask in [('all',ok),('gate',ok&eligible),('tail',ok&(raw!=0))]:
            risk.append(dict(h=h,sample=key,**skill(y,p,h,mask)))
        for yr in range(2021,2026):
            risk.append(dict(h=h,sample=str(yr),**skill(y,p,h,ok&(y.index.year==yr))))
        policies={'tail':raw,'cal':cal}
        if arm=='M':
            policies.update(long=np.abs(raw),short=-np.abs(raw),reverse=-raw,strict=raw)
        for key,side in policies.items():
            name=f'{arm}_{h}_{key}'
            z=y.loc[v].copy()
            if key=='strict':z.loc[(z.status==0)&z.gap,'status']=3
            f=select(z.add_prefix('main_'),side[v])
            f['model']=name;f['month']=f.decision.dt.strftime('%Y-%m')
            f['gap']=z.loc[f.decision,'gap'].values
            f['score']=(p[f'b{h}']-p[f's{h}']).loc[f.decision].values
            if len(f):trades.append(f)
            monthly[name]=f.groupby('month').bp.sum().reindex(VAL.astype(str),fill_value=0.)
            lo,hi=bootstrap(monthly[name])
            met=metrics(f,clock);pos=0
            for yr in range(2021,2026):
                a=metrics(f[f.decision.dt.year==yr],clock[clock.year==yr])
                annual.append(dict(model=name,year=yr,**a));pos+=int(a['net_bp']>0)
            for val,sub in f.groupby('side'):
                segments.append(dict(model=name,side=val,**metrics(sub,clock)))
            net=met['net_bp'];n=met['closed']
            passed=bool(n>=300 and pos>=4 and met['pf']>=1.2 and lo>0 and net-3*n>0 and not met['unknown'])
            results.append(dict(model=name,requests=np.count_nonzero(side),**met,positive_years=pos,low=lo,high=hi,
                no_fee=net+3*n,double_fee=net-3*n,gaps=f.gap.sum(),passed=passed))
    for name,data in [('results',results),('skill',risk),('annual',annual),('thresholds',logs),('segments',segments)]:
        pd.DataFrame(data).to_csv(R/f'{arm}_{name}.csv',index=False)
    pd.DataFrame(monthly).to_csv(R/f'{arm}_monthly.csv')
    pd.concat(trades,ignore_index=True).to_parquet(R/f'{arm}_trades.parquet')
    events.to_parquet(R/f'{arm}_events.parquet')
    (R/f'{arm}_cutoffs.json').write_text(json.dumps(archive))
    print(arm,len(events),sum(map(len,trades)),flush=True)
if __name__=='__main__':
    import sys
    for k in sys.argv[1:] or ARMS:evaluate(k)

