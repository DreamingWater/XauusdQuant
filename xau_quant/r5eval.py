"""Same chronological event clocks for labels, calibration and fills."""
import json
import pandas as pd,numpy as np
from sklearn.metrics import roc_auc_score
from .r5fit import R,GROUPS,closed,dataset,cutoff,ms
from .r5data import PRIOR
from .r4eval import VAL,HIST,days
from .r1risk import select,metrics,bootstrap

def read(name):
    y=dataset(name);h=GROUPS[name]
    px=[]
    for m in HIST:
        a=cutoff(m.year,m.month)
        f=pd.read_parquet(R/f'{name}_{m}.parquet')
        log=json.loads((R/f'{name}_{m}.json').read_text())
        mask=(y.index>=a)&(y.index<a+pd.offsets.MonthBegin())&y.keep
        assert f.index.equals(y.index[mask])
        assert log['n']==closed(y,a,h).sum() and log['test']==len(f) and log['latest']<ms(a)
        assert log['structure']+log['leaves']==log['n'] and np.isfinite(f.values).all()
        px.append(f)
    p=pd.concat(px)
    d=y.loc[p.index].join(p)
    assert np.min(np.diff(d.index.as_unit('ms').asi8))>(h+1)*60000
    return d

def entry(d):
    side=np.sign(d.buy_ev.values-d.sell_ev.values).astype(int)
    def best(k):return np.where(side>0,d['buy_'+k],d['sell_'+k])
    mean=side*(best('ev')>0)
    return side,mean,mean*((best('q10')>=-2)&(best('up')>best('down')))

def calibrate(d,h,rule):
    result=np.zeros(len(d),dtype=int)
    rows=[]
    for m in list(VAL)+[pd.Period('2026-01',freq='M')]:
        a=cutoff(m.year,m.month)
        train=closed(d,a,h)&(d.index>=a-pd.DateOffset(months=24))
        ev=(d.index>=a)&(d.index<a+pd.offsets.MonthBegin())
        for v,col in [(1,'buy'),(-1,'sell')]:
            use=train&(rule==v)
            net=d[col].values[use]
            score=(net.sum()-90)/(len(net)+30)
            take=(len(net)>=30 and score>0)
            if take:result[ev&(rule==v)]=v
            rows.append(dict(month=str(m),side=v,n=len(net),ev=score,enabled=take,
                           latest=d.exit.values[use].max() if len(net) else 0))
    return result,rows

def diagnostics(name,d):
    rows=[];bins=[]
    ok=(d.status==0)&(d.index.year>=2021)
    for group,mask in [('all',ok)]+[(str(j),ok&(d.family==j)) for j in [1,2,3]]:
        x=d.loc[mask]
        if len(x)<10:continue
        diff=x.buy_ev-x.sell_ev
        actual=x.buy-x.sell
        for s in ['buy','sell']:
            r=x[s]/x.risk
            p=x[s+'_win']
            q10=x[s+'_q10'];q90=x[s+'_q90'];q50=x[s+'_q50']
            ev=x[s+'_ev']*x.risk
            pred_loss=x[s+'_loss']*x.risk
            pred_gain=x[s+'_gain']*x.risk
            down=r<-.5;up=r>.25
            rows.append(dict(name=name,event=group,side=s,n=len(x),auc=roc_auc_score(actual>0,diff),
                hit=np.mean((actual>0)==(diff>0)),always_long=np.mean(actual>0),long_share=np.mean(diff>0),
                ic=actual.corr(diff,method='spearman'),win=p.mean(),win_obs=(r>0).mean(),brier=np.mean((p-(r>0).astype(int))**2),
                up=x[s+'_up'].mean(),up_obs=up.mean(),down=x[s+'_down'].mean(),down_obs=down.mean(),
                net=ev.mean(),net_obs=x[s].mean(),gain=pred_gain.mean(),gain_obs=x[s].clip(lower=0).mean(),
                loss=pred_loss.mean(),loss_obs=(-x[s]).clip(lower=0).mean(),
                q10_obs=np.mean(r<=q10),q50_obs=np.mean(r<=q50),q90_obs=np.mean(r<=q90),
                coverage=np.mean((r>=q10)&(r<=q90)),width=((q90-q10)*x.risk).mean(),
                quantile_loss=np.mean([np.maximum(q*(r-pred),(q-1)*(r-pred))*x.risk for q,pred in [(.1,q10),(.5,q50),(.9,q90)]])))
            if group=='all':
                for b,g in x.groupby(pd.qcut(ev,10,labels=False,duplicates='drop')):
                    bins.append(dict(name=name,side=s,decile=b+1,n=len(g),predicted=ev.loc[g.index].mean(),
                                     actual=g[s].mean(),win_pred=g[s+'_win'].mean(),win=(g[s]>0).mean()))
    return rows,bins

def evaluate():
    old=pd.concat([pd.read_parquet(PRIOR/f'M_{m}.parquet') for m in VAL])
    years=range(2021,2026)
    calendar=days()
    summaries=[];monthly={};annual=[];segments=[];logs=[];diags=[];bins=[];fills=[]
    for name,h in GROUPS.items():
        d=read(name)
        rows,bt=diagnostics(name,d)
        diags.extend(rows);bins.extend(bt)
        side,mean,rule=entry(d)
        cal,history=calibrate(d,h,rule)
        logs.extend(dict(name=name,**r) for r in history)
        ix=d.index.year>=2021
        d=d.loc[ix].copy()
        d['side']=side[ix];d['mean_rule']=mean[ix];d['primary']=rule[ix];d['cal']=cal[ix]
        d.to_parquet(R/f'{name}_decisions.parquet')
        s=side[ix]
        oldscore=old.loc[d.index,f'b{h}']-old.loc[d.index,f's{h}']
        tests={'primary':rule[ix],'cal':cal[ix],'mean':mean[ix],'all':s,
               'reverse':-s,'long':np.ones(len(s)),'short':-np.ones(len(s)),
               'r4':np.sign(oldscore.values)}
        if name!='grid60':
            tests.update(follow=d.impulse.values,fade=-d.impulse.values)
        if name.startswith('event'):
            for j in (1,2,3):tests[f'kind{j}']=s*(d.family.values==j)
        for strategy,signal in tests.items():
            key=name+'_'+strategy
            f=select(d[['status','entry','exit','buy','sell']].add_prefix('main_'),signal)
            f['bp']=f.bp.astype(float)
            assert len(f)==np.count_nonzero(signal)
            x=d.loc[f.decision]
            f['model']=key;f['month']=f.decision.dt.strftime('%Y-%m')
            for c in ['family','impulse','risk','gap']:f[c]=x[c].values
            for c in ['ev','q10','q50','q90','win','down','up','es10']:
                pred=np.where(f.side==1,x['buy_'+c],x['sell_'+c])
                f[c]=pred*(f.risk if c in ['ev','q10','q50','q90','es10'] else 1.)
            y=np.where(f.side==1,x.buy,x.sell)
            assert np.allclose(f.bp.to_numpy(float),y.astype(float),equal_nan=True)
            if len(f):fills.append(f)
            pnl=f.groupby('month').bp.sum().reindex(VAL.astype(str),fill_value=0.)
            monthly[key]=pnl;lo,hi=bootstrap(pnl)
            met=metrics(f,calendar)
            pos=0
            for yr in years:
                a=metrics(f[f.decision.dt.year==yr],calendar[calendar.year==yr])
                pos+=int(a['net_bp']>0)
                annual.append(dict(model=key,year=yr,**a))
            if strategy in ('primary','mean','cal','all'):
                for c in ('side','family'):
                    for val,g in f.groupby(c):
                        segments.append(dict(model=key,group=c,value=val,**metrics(g,calendar)))
            n=met['closed'];net=met['net_bp']
            passed=bool(n>=300 and pos>=4 and met['pf']>=1.2 and lo>0 and net-3*n>0 and met['unknown']==0)
            live=f[f.status==0]
            summaries.append(dict(model=key,requests=len(f),**met,positive_years=pos,low=lo,high=hi,passed=passed,
                predicted=live.ev.mean(),no_fee=net+3*n,double_fee=net-3*n,drop5=net-live.bp.nlargest(5).sum(),
                gaps=live.gap.sum(),no_gap=net-live.loc[live.gap,'bp'].sum(),active_months=live.month.nunique()))
        print(name,len(d),flush=True)
    for k,z in [('results',summaries),('annual',annual),('dist',diags),('ev_bins',bins),('calibration',logs),('segments',segments)]:
        pd.DataFrame(z).to_csv(R/(k+'.csv'),index=False)
    pd.concat(fills,ignore_index=True).to_parquet(R/'trades.parquet')
    mon=pd.DataFrame(monthly)
    mon.to_csv(R/'monthly.csv')
    dif=[]
    for strategy in ['primary','all','mean','cal']:
        for ref in ['grid60_'+strategy,'overlap60_'+strategy,'event60_r4','event60_long','event60_short']:
            delta=mon['event60_'+strategy]-mon[ref]
            l,u=bootstrap(delta)
            dif.append(dict(policy=strategy,against=ref,delta=delta.sum(),low=l,high=u,months_up=(delta>0).sum()))
    pd.DataFrame(dif).to_csv(R/'paired.csv',index=False)
if __name__=='__main__':evaluate()


