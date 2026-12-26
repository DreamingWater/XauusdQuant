"""Replay from the first affected fit. Unchanged labels and transforms are verified before reuse."""
import json,shutil,time,joblib,numpy as np,pandas as pd
from . import r3fit as base
from .r3data import R,ROOT,load
from .r3fit import cutoff,ms,fitmask,model
D=R/'corrected'
def merge(t,b,a):
    z=pd.read_parquet(R/'recovered.parquet')
    assert len(z)==9 and z.timestamp.dt.strftime('%Y-%m').eq('2021-03').all()
    u=np.r_[t,z.time];o=np.argsort(u,kind='stable')
    return u[o],np.r_[b,z.bid][o],np.r_[a,z.ask][o]

def regenerate():
    D.mkdir(exist_ok=True)
    x,e=base.data()
    original=e.copy()
    change=pd.read_csv(R/'overlay_checks.csv').query('changed')
    assert len(change)==2
    for row in change.itertuples():
        tag='main' if row.minutes==30 else 'short'
        for k in ['exit','wait','buy','sell']:
            e.loc[pd.Timestamp(row.decision),tag+'_'+k]=getattr(row,k)
    # No new quoted minute. The next complete feature vector starts after the affected bars expire.
    z=pd.read_parquet(R/'recovered.parquet')
    assert z.timestamp.dt.floor('min').nunique()==1
    assert not len(e.loc['2021-03-29 14:15':'2021-03-29 17:29'])
    assert np.array_equal(e.main_buy>e.main_sell,original.main_buy>original.main_sell)
    for f in (original,e):f['target']=np.maximum(f.main_buy,f.main_sell)>.25*f.risk
    assert np.array_equal(e.target,original.target)
    e.drop(columns=['gate','risk','target']).to_parquet(D/'endpoints.parquet')
    for m in pd.period_range('2019-01','2021-03',freq='M'):
        for file in [f'p{m}.parquet',f'{m}.json']:shutil.copyfile(R/file,D/file)
    start=time.time()
    base.R=D
    for yr in range(2021,2027):
        archive=yr==2026
        y=e[e.index.year<=yr]
        v=base.design(x.iloc[:len(y)],y,yr)
        prior=y.index.get_indexer(y.index-pd.Timedelta(minutes=15))
        main=y[['main_buy','main_sell']].values
        short=y[['short_buy','short_sell']].values
        for m in range(4 if yr==2021 else 1,2 if archive else 13):
            a=cutoff(yr,m);tag=f'{yr}-{m:02}'
            dst=D/f'p{tag}.parquet'
            if dst.exists():continue
            source=R/('archive.json' if archive else f'p{tag}.parquet')
            for _ in range(240):
                if source.exists():break
                time.sleep(5)
            tr=fitmask(y,a)
            assert np.array_equal(tr,fitmask(original.iloc[:len(y)],a))
            ev=(y.index>=a)&(y.index<a+pd.offsets.MonthBegin())
            if not archive:out=pd.read_parquet(source)
            else:
                for k in ['up','opportunity']:shutil.copyfile(R/f'{k}.ubj',D/f'{k}.ubj')
            for name,label in [('raw',main),('remain',main-short)]:
                idx=np.flatnonzero((prior>=0)&tr[prior]) if name=='remain' else tr
                target=label[prior[idx]] if name=='remain' else label[idx]
                b,p=model(v[idx],target.astype('f4'),v[ev])
                if archive:b.save_model(D/f'{name}.ubj')
                else:out[name+'L'],out[name+'S']=p.T
            file='archive.json' if archive else tag+'.json'
            info=json.loads((R/file).read_text())
            info['latest']=int(y.main_exit.values[tr].max())
            (D/file).write_text(json.dumps(info))
            if not archive:
                tmp=dst.with_suffix('.tmp');out.to_parquet(tmp);tmp.replace(dst)
            print(tag,round(time.time()-start,1),flush=True)
if __name__=='__main__':regenerate()
