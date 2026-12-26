"""Check purging, real executions, event clock consistency and model reloads."""
from .r5fit import R,GROUPS,closed,dataset,cutoff,ms,predict
from .r5data import PRIOR,DAY
from .r4data import ROOT,read,MONTHS,digest
from .r4eval import VAL
from .r5eval import entry
import json,joblib
import numpy as np,pandas as pd

def check():
    x=pd.read_parquet(R/'features.parquet').tail(200)
    cal=pd.read_csv(R/'calibration.csv')
    assert len(cal)==len(GROUPS)*61*2
    for row in cal.itertuples():
        assert row.latest<ms(pd.Timestamp(row.month+'-01',tz='UTC'))
    details=[]
    for name,h in GROUPS.items():
        y=dataset(name);a=cutoff(2026)
        info=json.loads((R/f'{name}_archive.json').read_text())
        assert info['n']==closed(y,a,h).sum() and info['latest']<ms(a) and info['test']==0
        archive=joblib.load(R/f'{name}_archive.joblib')
        test=x.copy()
        test['risk']=(x.sigma*np.sqrt(h/5)).clip(6,100)
        test['friction']=(x.m5_spread_bp+3)/test.risk
        assert list(test)==archive['columns']
        for key in ['buy','sell']:
            forests=archive[key]
            assert len(forests[2])==info['leaves']
            pred=predict(forests,test.values.astype('f4'))
            assert np.isfinite(pred).all() and np.all(pred[:,6]<=pred[:,7]) and np.all(pred[:,7]<=pred[:,8])
        t=y.index.as_unit('ms').asi8
        n=np.sum(np.diff(t)<=(h+1)*60000)
        if name!='overlap60':assert not n
        stream=y.loc[y.keep]
        assert (np.diff(stream.index.as_unit('ms').asi8)>(h+1)*60000).all()
        d=pd.read_parquet(R/f'{name}_decisions.parquet')
        assert d.index.equals(stream.index[stream.index.year>=2021])
        assert np.array_equal(entry(d)[2],d.primary)
        if name=='event60':base=d.index
        if name=='overlap60':assert base.equals(d.index)
        details.append(dict(model=name,adjacent_overlaps=n,training=info['n'],partition=info['structure'],leaf=info['leaves'],n=len(d)))
        print(name,info['n'],len(d),flush=True)
    pd.DataFrame(details).to_csv(R/'archive.csv',index=False)
    f=pd.read_parquet(R/'trades.parquet')
    mon=pd.read_csv(R/'monthly.csv',index_col=0)
    sums=pd.read_csv(R/'results.csv',index_col='model')
    for name,row in sums.iterrows():
        g=f[f.model==name]
        assert g.decision.is_unique and g.decision.is_monotonic_increasing
        assert len(g)==row.requests==row.closed+row.miss+row.unknown
        h=GROUPS[name.split('_')[0]]
        assert (np.diff(g.decision.array.as_unit('ms').asi8)>(h+1)*60000).all()
        assert np.allclose(mon[name],g.groupby('month').bp.sum().reindex(mon.index,fill_value=0.))
        assert abs(g.bp.sum()-row.net_bp)<1e-6
    f['h']=f.model.str.split('_').str[0].map(GROUPS)
    manifest=pd.read_csv(ROOT/'R1_QA/train_2016_2025.csv')
    count=0
    for month in VAL:
        g=f[f.month==str(month)]
        j=MONTHS.get_loc(month)
        assert digest(ROOT/'ticks/development'/f'{month}.parquet')==manifest.sha256[j]
        t,b,a=read(j)
        start=g.decision.array.as_unit('ms').asi8
        due=start+g.h.values*60000
        if j<119 and due.max()+60000>=t[-1]:
            u,v,w=read(j+1)
            n=np.searchsorted(u,due.max()+60001)
            t=np.r_[t,u[:n]];b=np.r_[b,v[:n]];a=np.r_[a,w[:n]]
        i=np.searchsorted(t,start,side='right')
        k=np.searchsorted(t,due,side='right')
        assert np.all(i<len(t))
        miss=t[i]-start>60000
        unknown=(k==len(t))|(t[k.clip(max=len(t)-1)]-due>60000)
        status=np.select([miss,unknown],[1,2],0)
        assert np.array_equal(status,g.status.values)
        ok=status==0
        i=i[ok];k=k[ok]
        complete=g[ok]
        assert np.array_equal(complete.entry.array.as_unit('ms').asi8,t[i])
        assert np.array_equal(complete.exit.array.as_unit('ms').asi8,t[k])
        # Multiply as float to avoid overflow for rare large price moves.
        val=np.where(complete.side==1,b[k]-a[i],b[i]-a[k])*20000./(a[i]+b[i])-3
        assert np.allclose(val,complete.bp,atol=1e-9,rtol=0)
        gaps=np.flatnonzero(np.diff(t)>120000)+1
        assert np.array_equal(gaps.searchsorted(k,'right')!=gaps.searchsorted(i,'right'),complete.gap)
        count+=len(val)
    f.loc[f.status!=0].to_csv(R/'exceptions.csv',index=False)
    print('checked',len(f),'closed',count,'exceptions',len(f)-count,'unique decision dates and horizons',len(f.drop_duplicates(['decision','h'])))
if __name__=='__main__':check()
