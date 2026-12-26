"""Audit all deployment archives and fills. Generate paired score diagnostics."""
import json,joblib
import numpy as np,pandas as pd,lightgbm as lgb
from .r4fit import getlabels,R,trainmask,cutoff,ms,H
from .r4eval import ARMS,VAL,HIST,readpred,gate
from .r4data import read,MONTHS
from .r1risk import bootstrap
from .r4mine import compute
def checkfits(d,x,arm):
    p=readpred(arm,d.index[d.index.year>=2019])
    lengths=dict(G=68,D=88,S=100,M=112)
    info=json.loads((R/f'{arm}_archive.json').read_text())
    for h in H:
        y=getlabels(d,h)
        q=info[str(h)]
        assert q['n']==trainmask(y,cutoff(2026),h).sum() and q['test']==0 and q['latest']<ms(cutoff(2026))
        assert q['ncols']==lengths[arm]
        inp=x.iloc[:,:q['ncols']]
        if arm=='M':
            f=pd.read_csv(R/f'mining_2025_{h}.csv').query('chosen>0').sort_values('chosen')
            inp=np.column_stack([inp.values]+[compute(x,json.loads(k)) for k in f.spec])
        for s in ['buy','sell']:
            model=lgb.Booster(model_file=str(R/f'{arm}_{h}_{s}.txt'))
            v=model.predict(inp,num_threads=2)
            assert len(v)==len(x) and np.isfinite(v).all() and np.all((v>0)&(v<1))
        for m in HIST:
            a=cutoff(m.year,m.month)
            log=json.loads((R/f'{arm}_{m}.json').read_text())[str(h)]
            assert log['n']==trainmask(y,a,h).sum()
    th=pd.read_csv(R/f'{arm}_thresholds.csv')
    assert len(th)==240 and all(r.latest<ms(pd.Timestamp(r.month+'-01',tz='UTC')) for r in th.itertuples())
    print('checked',arm,len(p),'OOF rows',flush=True)
def checktrades(f,mon,sums):
    for k,row in sums.iterrows():
        h=f[f.model==k]
        assert h.decision.is_monotonic_increasing and h.decision.is_unique
        assert len(h)==row.closed+row.miss+row.unknown
        assert np.allclose(mon[k],h.groupby('month').bp.sum().reindex(mon.index,fill_value=0.))
        busy=-1
        for r in h.itertuples():
            assert ms(r.decision)>busy
            if r.status==0:
                assert r.decision<r.entry<r.exit
                busy=ms(r.exit)
            elif r.status>1:busy=ms(r.decision.normalize()+pd.Timedelta(days=1))-1
    checked=0
    for m,g in f.groupby('month'):
        k=MONTHS.get_loc(m)
        t,b,a=read(k)
        if k<119 and ms(g.decision.max())+241*60000>t[-1]:
            u,v,w=read(k+1)
            t=np.r_[t,u];b=np.r_[b,v];a=np.r_[a,w]
        gaps=np.r_[0,np.cumsum(np.diff(t)>120000)]
        for r in g.itertuples():
            d=ms(r.decision);due=d+int(r.model.split('_')[1])*60000
            i,j=np.searchsorted(t,[d,due],side='right')
            if i==len(t) or t[i]-d>60000:assert r.status==1;continue
            assert ms(r.entry)==t[i]
            if j==len(t) or t[j]-due>60000:assert r.status==2;continue
            gap=gaps[j]!=gaps[i]
            assert gap==r.gap
            if gap and r.model.endswith('strict'):assert r.status==3;continue
            val=(b[j]-a[i]) if r.side==1 else (b[i]-a[j])
            assert r.status==0 and ms(r.exit)==t[j] and abs(val*2e4/(a[i]+b[i])-3-r.bp)<1e-9
            checked+=1
    print('checked',len(f),'records',checked,'closed',flush=True)
def run():
    d=pd.read_parquet(R/'gold.parquet')
    x=d.iloc[-300:,:68].join(pd.read_parquet(R/'macro.parquet').tail(300)).join(pd.read_parquet(R/'spot.parquet').tail(300))
    for arm in ARMS:checkfits(d,x,arm)
    for name in ['skill','results','segments','annual','thresholds']:
        data=pd.concat([pd.read_csv(R/f'{a}_{name}.csv').assign(arm=a) for a in ARMS])
        data.to_csv(R/f'{name}.csv',index=False)
    f=pd.concat([pd.read_parquet(R/f'{a}_trades.parquet') for a in ARMS],ignore_index=True)
    mon=pd.concat([pd.read_csv(R/f'{a}_monthly.csv',index_col=0) for a in ARMS],axis=1)
    mon.to_csv(R/'monthly.csv')
    sums=pd.read_csv(R/'results.csv',index_col=0)
    rows=[]
    for h in H:
        for mode in ['cal','tail']:
            for a,b in [('D','G'),('S','D'),('M','S'),('M','G')]:
                v=mon[f'{a}_{h}_{mode}']-mon[f'{b}_{h}_{mode}']
                lo,hi=bootstrap(v)
                rows.append(dict(h=h,mode=mode,change=a+'-'+b,bp=v.sum(),low=lo,high=hi))
    pd.DataFrame(rows).to_csv(R/'paired.csv',index=False)
    del d,x
    checktrades(f,mon,sums)
if __name__=='__main__':run()
