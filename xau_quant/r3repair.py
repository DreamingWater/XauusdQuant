"""Audited development overlay. No splicing of cross-market OHLC."""
from pathlib import Path
import lzma
import pandas as pd,numpy as np
from .r3data import R,ROOT,load,endpoint
from .r1fit import ms
def decoded(h):
    f=R/(h.strftime('%Y%m%d%H')+'.bi5')
    if not f.exists():return
    z=np.frombuffer(lzma.decompress(f.read_bytes(),memlimit=256*1024**2),dtype=[('dt','>u4'),('a','>u4'),('b','>u4'),('av','>f4'),('bv','>f4')])
    t=z['dt'].astype('int64')+ms(h)
    assert (np.diff(t)>=0).all() and (z['dt']<3600000).all()
    return pd.DataFrame(dict(time=t,bid=z['b'].astype('i4'),ask=z['a'].astype('i4'),bid_volume=z['bv'].astype('f4'),ask_volume=z['av'].astype('f4')))
def repair():
    audit=[];overlay=[]
    g=pd.read_csv(R/'gaps.csv')
    for i,row in g.iterrows():
        a,b=pd.Timestamp(row.start),pd.Timestamp(row.end)
        frames=[decoded(h) for h in pd.date_range(a.floor('h'),b.floor('h'),freq='h')]
        status='unavailable';n=0;residual=np.nan
        if all(f is not None for f in frames):
            v=pd.concat(frames,ignore_index=True)
            v=v[v.time.between(ms(a),ms(b))]
            status='mismatch'
            edges=np.array([[ms(a),row.bid0,row.ask0],[ms(b),row.bid1,row.ask1]],dtype='int64')
            if len(v)>=2 and np.array_equal(v.iloc[[0,-1]][['time','bid','ask']].values,edges):
                if (np.diff(v.time)>0).all() and (v.ask>=v.bid).all() and (v.bid>0).all() and np.isfinite(v.values).all():
                    residual=np.diff(v.time).max()/1000
                    n=len(v)-2
                    status='still_silent' if not n else ('resolved' if residual<=120 else 'partial')
                    if n:overlay.append(v.iloc[1:-1].assign(gap_id=i))
        audit.append(dict(gap_id=i,start=a,end=b,seconds=row.seconds,status=status,added=n,remaining_max_s=residual))
    z=pd.DataFrame(audit)
    z.to_csv(R/'gap_review.csv',index=False)
    print(z.groupby('status').added.agg(['size','sum']))
    if not overlay:return
    extra=pd.concat(overlay).sort_values('time')
    assert extra.time.is_unique
    extra['timestamp']=pd.to_datetime(extra.time,unit='ms',utc=True)
    extra.to_parquet(R/'recovered.parquet',index=False)
    print(extra.groupby(extra.timestamp.dt.year).size())
    tests=[]
    e=pd.read_parquet(R/'endpoints.parquet')
    for m,sub in extra.groupby(extra.timestamp.dt.strftime('%Y-%m')):
        ix=e.index[e.index.strftime('%Y-%m')==m]
        t,b,a=load(ROOT/'ticks/development'/f'{m}.parquet')
        assert (t.searchsorted(sub.time,'left')==t.searchsorted(sub.time,'right')).all()
        u=np.r_[t,sub.time];o=np.argsort(u,kind='stable')
        d=ix.as_unit('ms').asi8
        for key,h in [('main',30),('short',15)]:
            ids=np.flatnonzero((sub.time.values.searchsorted(d+1860000,'right')>sub.time.values.searchsorted(d,'right'))&(d+1860000<t[-1]))
            if not len(ids):continue
            y=endpoint(u[o],np.r_[b,sub.bid][o],np.r_[a,sub.ask][o],d[ids],h)
            y.index=ix[ids]
            for col in ['entry','exit','buy','sell','gap','status']:y['original_'+col]=e.loc[y.index,key+'_'+col]
            y['minutes']=h
            tests.append(y)
    if tests:
        f=pd.concat(tests)
        f['changed']=(f.status!=f.original_status)|((f.status==0)&((f.entry!=f.original_entry)|(f.exit!=f.original_exit)))
        f.to_csv(R/'overlay_checks.csv')
        print('decisions',len(f),'changed',f.changed.sum())
if __name__=='__main__':repair()
