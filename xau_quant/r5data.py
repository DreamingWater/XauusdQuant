"""Causal event clock and immutable development-only schedules."""
import numpy as np,pandas as pd
from .r4data import R as PRIOR,ROOT,digest,development,allowed,CUT
from .r4fit import getlabels
from .data import TRAIN
R=ROOT/'r5_run'
GROUPS={'event30':30,'event60':60,'event240':240,'grid60':60,'overlap60':60}
DAY=86400000

def record(file):
    hashes=pd.read_csv(PRIOR/'hashes.csv').set_index('file').sha256
    assert digest(file)==hashes[str(file.relative_to(ROOT))]
    return pd.read_parquet(file)

def detect(b):
    development(b.index)
    assert b.index.is_unique and (b.available_utc==b.index+pd.Timedelta(minutes=5)).all()
    clean=b.full_minutes&~b.ambiguous_close&~b.same_ms_conflict
    bid=b.bid_close.where(clean)
    ret=bid.pct_change(fill_method=None)*10000
    sig=ret.shift(1).rolling(12).std().clip(lower=.2)
    hi=b.bid_high.where(clean).shift(1).rolling(12).max()
    lo=b.bid_low.where(clean).shift(1).rolling(12).min()
    complete=(b.index.to_series().diff(13)==pd.Timedelta(minutes=65))&sig.notna()&clean
    margin=np.maximum(b.ask_close-bid,.2*sig*bid/10000)
    up=bid>hi+margin;down=bid<lo-margin
    wickup=(b.bid_high>hi+margin)&(bid<=hi)&(bid>=lo)
    wickdown=(b.bid_low<lo-margin)&(bid>=lo)&(bid<=hi)
    falseup=wickup&~wickdown;falsedown=wickdown&~wickup
    shock=ret.abs()>=2*sig
    typ=np.select([up|down,falseup|falsedown,shock],[1,2,3],0)
    direction=np.select([up|falseup,down|falsedown,shock],[1,-1,np.sign(ret)],0)
    f=pd.DataFrame(dict(family=typ,impulse=direction,sigma=sig,shock=ret/sig,
        location=(bid-lo)/(hi-lo).clip(lower=.001),width=(hi-lo)*10000/bid/sig,
        excursion_up=(b.bid_high-hi)*10000/bid/sig,excursion_down=(lo-b.bid_low)*10000/bid/sig,
        candle=(bid-b.bid_open)*10000/bid/sig),index=b.index)
    f.loc[~complete,:]=np.nan
    f.index=pd.DatetimeIndex(b.available_utc)+pd.Timedelta(seconds=1)
    return f

def schedule(index,candidate,h,status):
    development(index)
    assert index.is_unique
    t=index.as_unit('ms').asi8
    until=-1;keep=np.zeros(len(index),bool)
    for k in np.flatnonzero(candidate):
        if t[k]<=until:continue
        keep[k]=True
        until=t[k]+(h+1)*60000
        # At first possible subsequent decision the exit timeout is already known.
        if status[k]==2:until=(until//DAY+1)*DAY-1
    assert (np.diff(t[keep])>(h+1)*60000).all()
    return keep

def build():
    f=ROOT/'bars_checked'/TRAIN/'M5.parquet'
    assert digest(f)=='b11d0b455f3851e7761bee6e138a37e45641365f90d0d3d490c20903c0bc6679'
    b=pd.read_parquet(f)
    d=record(PRIOR/'gold.parquet')
    events=detect(b).reindex(d.index)
    development(d.index)
    x=d.iloc[:,:68].copy()
    for name in ['macro','spot']:
        z=record(PRIOR/f'{name}.parquet')
        assert z.index.equals(x.index)
        x[name+'_missing']=z.isna().mean(1)
        x=x.join(z.fillna(0))
    x=x.join(events)
    rows=[]
    for name,h in GROUPS.items():
        if name=='overlap60':continue
        y=getlabels(d,h)
        risk=(events.sigma*np.sqrt(h/5)).clip(6,100)
        in_time=allowed(d.index,h)
        assert np.array_equal(in_time,y.status.values!=4)
        base=in_time&events.sigma.notna().values&(x.m5_spread_bp<=.2*risk).values
        candidate=base if name=='grid60' else base&(events.family.values>0)
        keep=schedule(d.index,candidate,h,y.status.values)
        stream=y.loc[candidate].copy()
        stream['risk']=risk[candidate]
        stream['keep']=keep[candidate]
        stream['family']=events.family[candidate].astype(int)
        stream['impulse']=events.impulse[candidate].astype(int)
        if name!='event60':stream=stream[stream.keep]
        stream.to_parquet(R/f'{name}.parquet')
        for year in range(2016,2026):
            ix=d.index.year==year
            rows.append(dict(name=name,year=year,clock=int(ix.sum()),eligible=int((ix&base).sum()),
                raw=int((ix&candidate).sum()),kept=int((ix&keep).sum()),closed=int((ix&keep&(y.status==0)).sum()),
                miss=int((ix&keep&(y.status==1)).sum()),unknown=int((ix&keep&(y.status==2)).sum())))
        print(name,candidate.sum(),keep.sum(),stream[stream.keep].status.value_counts().to_dict(),flush=True)
    x=x[x.sigma.notna()].astype('f4')
    assert np.isfinite(x.values).all()
    x.to_parquet(R/'features.parquet')
    pd.DataFrame(rows).to_csv(R/'sampling.csv',index=False)
if __name__=='__main__':build()
