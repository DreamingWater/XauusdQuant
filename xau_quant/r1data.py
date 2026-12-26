"""Build development-only fold inputs, in monthly chunks."""
import time
import psutil
from pathlib import Path
import pandas as pd
import numpy as np
import pyarrow.parquet as pq
from .data import ROOT,TRAIN,START,CUT,digest,development
from .opportunities import bar_signals
from .execution import BacktestEngine
P=ROOT/'r1_run'
def quotes(t,b,a,d,h):
    # All arrays UTC ms. No equal-ms conflicting prices in verified development inputs.
    i=t.searchsorted(d,'right')
    j=t.searchsorted(d+h*60000,'right')
    n=len(t)
    i0=i.clip(max=n-1);j0=j.clip(max=n-1)
    gaps=np.flatnonzero(np.diff(t)>120000)+1
    status=np.select([(i==n)|(t[i0]-d>60000),(j==n)|(t[j0]-d-h*60000>60000),
                      gaps.searchsorted(j,'right')!=gaps.searchsorted(i,'right')],
                      [1,2,3],default=0)
    mid=(a[i0].astype(float)+b[i0])/2
    l=(b[j0]-a[i0])*10000/mid-3
    s=(b[i0]-a[j0])*10000/mid-3
    return np.column_stack([status,t[i0],t[j0],np.where(status,np.nan,l),np.where(status,np.nan,s)])
def micro5(t,b,a):
    k=t//300000
    i=np.r_[0,np.flatnonzero(np.diff(k))+1]
    avg=(b+a)*.5
    spread=(a-b)*1e4/avg
    changes=np.sign(np.diff(avg,prepend=avg[0])).astype('i4')
    changes[i]=0
    moves=np.add.reduceat(np.abs(changes),i)
    distinct=np.add.reduceat(np.diff(t,prepend=-1)!=0,i)
    return pd.DataFrame(dict(tick_spread=np.add.reduceat(spread,i)/np.diff(np.r_[i,len(t)]),
        tick_moves=moves,tick_distinct=distinct,tick_imbalance=np.add.reduceat(changes,i)/np.maximum(1,moves),
        tick_spread_max=np.maximum.reduceat(spread,i),tick_changes_per_ms=moves/distinct),
        index=pd.to_datetime((k[i]+1)*300000,unit='ms',utc=True))
def load(f):
    r=pq.read_table(f,columns=['timestamp','bid','ask'])
    return tuple(r[k].to_numpy().astype('int64' if k=='timestamp' else 'int32',copy=False) for k in r.column_names)
def build():
    starttime=time.time()
    (P/'inputs').mkdir(exist_ok=True)
    files=pd.read_csv(ROOT/'R1_QA/train_2016_2025.csv')
    periods=pd.period_range('2016-01','2025-12',freq='M')
    assert list(files.file.map(lambda x:Path(x).stem))==list(periods.astype(str))
    for r in files.itertuples():
        f=Path(r.file)
        assert f.resolve().parent==ROOT/'ticks/development' and digest(f)==r.sha256
        assert str(pq.ParquetFile(f).schema_arrow.field('timestamp').type)=='timestamp[ms, tz=UTC]'
    meta=pd.read_csv(ROOT/'bars_checked/summary.csv',nrows=3)
    for r in meta.itertuples():
        assert r.split==TRAIN and digest(ROOT/'bars_checked'/TRAIN/f'M{r.minutes}.parquet')==r.sha256
    prev=None
    for m,p in enumerate(periods):
        start=p.start_time.tz_localize('UTC'); end=(p+1).start_time.tz_localize('UTC')
        dst=P/'inputs'/f'{p}.parquet'
        if dst.exists():
            prev=pd.read_parquet(dst,columns=['tick_spread','tick_moves','tick_distinct','tick_imbalance','tick_spread_max','tick_changes_per_ms']).tail(1)
            prev.index=prev.index.floor('5min')
            continue
        t,b,a=load(files.file[m])
        assert len(t)==files.rows[m] and start.value//10**6<=t[0]<=t[-1]<end.value//10**6 and np.all(np.diff(t)>=0)
        eq=np.flatnonzero(np.diff(t)==0)
        assert ((a[eq]==a[eq+1])&(b[eq]==b[eq+1])).all() and np.all(a>=b) and np.all(b>0)
        mic=micro5(t,b,a)
        if prev is not None:mic=pd.concat([prev,mic])
        prev=mic.tail(1)
        frames={}
        for n in (1,5,15):
            r=pd.read_parquet(ROOT/'bars_checked'/TRAIN/f'M{n}.parquet',
                filters=[('timestamp','>=',start-pd.Timedelta(hours=6)),('timestamp','<',end)])
            development(r.index)
            frames[n]=bar_signals(r,n)
        ix=frames[5].index+pd.Timedelta('1s')
        ny=ix.tz_convert('America/New_York')
        mins=ny.hour*60+ny.minute
        ix=ix[(ix>=start)&(ix<end)&(((ny.dayofweek+(mins>=1080))%7)<5)&((mins<1020)|(mins>=1080))]
        assert ix.is_unique and len(ix)>0
        x=pd.concat([v.reindex(ix,method='ffill',tolerance=pd.Timedelta(minutes=n)-pd.Timedelta('1ns')) for n,v in frames.items()],axis=1)
        x=x.join(mic.reindex(ix.floor('5min')).set_axis(ix))
        lon=ix.tz_convert('Europe/London')
        phase=(lon.hour*60+lon.minute)*np.pi/720
        x['time_sin']=np.sin(phase);x['time_cos']=np.cos(phase)
        assert x.shape[1]==68
        x=x.astype('float32')
        if m<119:
            f=pq.ParquetFile(files.file[m+1])
            extra=next(f.iter_batches(batch_size=200000,columns=['timestamp','bid','ask']))
            u=extra.column(0).to_numpy().astype('int64')
            assert u[0]>=end.value//1000000
            t=np.r_[t,u];b=np.r_[b,extra.column(1).to_numpy()];a=np.r_[a,extra.column(2).to_numpy()]
        d=ix.as_unit('ms').asi8
        ny=ix.tz_convert('America/New_York')
        rem=(1020-ny.hour*60-ny.minute)%1440
        for h,delay,name in [(30,1,'main'),(15,1,'short'),(60,1,'long'),(30,5,'slow')]:
            z=quotes(t,b,a,d+(delay-1)*1000,h)
            z[(rem<=h+1)|(d+(h+2)*60000>=CUT.value//1000000),0]=4
            for i,col in enumerate(['status','entry','exit','buy','sell']):
                x[name+'_'+col]=z[:,i].astype('int64' if i<3 else 'float64')
        # Cross-check real price units and exact next quote on a small development sample.
        for k in np.flatnonzero(x.main_status.values==0)[::500]:
            i,j=t.searchsorted([d[k]-1000,d[k]+1900000])
            e=BacktestEngine(pd.DataFrame(dict(bid=b[i:j]/1000,ask=a[i:j]/1000),index=pd.to_datetime(t[i:j],unit='ms',utc=True))).event(ix[k])
            assert e['status']=='closed' and np.allclose([e['long_bp'],e['short_bp']],x.iloc[k][['main_buy','main_sell']])
        x.index.name='decision'
        tmp=dst.with_suffix('.tmp')
        x.to_parquet(tmp);tmp.replace(dst)
        print(p,len(x),round(time.time()-starttime,1),round(psutil.Process().memory_info().rss/1e6),flush=True)
        del t,b,a,x
if __name__=='__main__':build()

