"""All-session XAUUSD candidates. No trading based on unclosed bars."""
import pandas as pd
import numpy as np
from .data import development, START, CUT, require
from .execution import BacktestEngine, Costs
from .factors import features

STEP=pd.Timedelta('5min')

def bar_signals(b,n):
    f=features(b,n)
    mid=((b.bid_close+b.ask_close)/2).where(b.full_minutes & ~b.ambiguous_close)
    ret=mid.pct_change(fill_method=None).where(b.index.to_series().diff()==pd.Timedelta(minutes=n))*10000
    d={}
    for length in [3,6,12]:
        g=ret.rolling(length)
        d[f'drift{length}']=g.mean()
        d[f'risk{length}']=g.std()
        d[f'efficiency{length}']=g.sum()/ret.abs().rolling(length).sum().clip(lower=1e-8)
        d[f'positive{length}']=(ret>0).rolling(length).mean().where(g.count()==length)
        d[f'extreme{length}']=ret.abs().rolling(length).max()
    extra=pd.DataFrame(d)
    extra.index=pd.DatetimeIndex(b.available_utc)
    return f.join(extra.add_prefix(f'm{n}_'))

def micro(t):
    development(t.index)
    # Within-bucket transitions only. Counts distinguish volume updates from price changes.
    mid=(t.ask+t.bid)/2
    key=t.index.floor('5min')
    change=np.sign(mid.diff()).where(key==pd.Series(key).shift().to_numpy(),0)
    z=pd.DataFrame(dict(spread=(t.ask-t.bid)*10000/mid,delta=change,
                        moves=change.abs(),distinct=~t.index.duplicated()),index=t.index)
    g=z.groupby(key)
    v=g.agg({'spread':'mean','moves':'sum','delta':'sum','distinct':'sum'})
    v['imbalance']=v.pop('delta')/v.moves.clip(lower=1)
    v['spread_max']=g.spread.max()
    v['changes_per_ms']=v.moves/v.distinct
    v.index+=STEP
    # Tick ordering within equal timestamps cannot establish a price path.
    conflict=(t.index.duplicated() & mid.diff().ne(0).to_numpy())
    v.loc[v.index.isin(key[conflict]+STEP),['moves','imbalance','changes_per_ms']]=np.nan
    return v.add_prefix('tick_')

def candidates(ticks,frames,start,end,horizon=30,costs=Costs(),batch_ms=1000):
    require(START<=start<end<=CUT and horizon in (15,30,60) and batch_ms in (1000,5000),'Window')
    development(ticks.index)
    b=frames[5]
    stamps=pd.DatetimeIndex(b.available_utc)+pd.Timedelta(milliseconds=batch_ms)
    local=stamps.tz_convert('America/New_York')
    minute=local.hour*60+local.minute
    remaining=(17*60-minute)%1440
    weekday=(local.dayofweek+(minute>=1080))%7
    ix=stamps[(stamps>=start)&(stamps<end)&(weekday<5)&(remaining>horizon+1)&
              ((minute<1020)|(minute>=1080))&(stamps+pd.Timedelta(minutes=horizon+2)<CUT)]
    development(ix)
    parts=[]
    for n in [1,5,15]:
        f=bar_signals(frames[n],n)
        parts.append(f.reindex(ix,method='ffill',tolerance=pd.Timedelta(minutes=n)-pd.Timedelta('1ns')))
    x=pd.concat(parts,axis=1)
    x=x.join(micro(ticks).reindex(ix.floor('5min')).set_axis(ix))
    clock=ix.tz_convert('Europe/London')
    phase=(clock.hour*60+clock.minute)*np.pi/720
    x['time_sin'],x['time_cos']=np.sin(phase),np.cos(phase)
    engine=BacktestEngine(ticks,costs=costs)
    y=engine.replay(ix,horizon).set_index('decision',drop=False)
    return x,y

def month_samples(catalog,month,**kwargs):
    p=pd.Period(month,freq='M')
    start=p.start_time.tz_localize('UTC')
    end=(p+1).start_time.tz_localize('UTC')
    if not START<=start<end<=CUT:raise PermissionError('Sealed')
    warm=max(START,start-pd.Timedelta(hours=6))
    bars={n:catalog.bars(n,warm,end) for n in [1,5,15]}
    chunks=[catalog.ticks(str(p))]
    if start>START:chunks.insert(0,catalog.ticks(str(p-1)).loc[warm:])
    if end<CUT:chunks.append(catalog.ticks(str(p+1)).loc[:end+pd.Timedelta(hours=2)])
    return candidates(pd.concat(chunks),bars,start,end,**kwargs)

def single_position(events):
    """Skip overlapping signals. Unresolved open risk blocks further entries."""
    development(pd.DatetimeIndex(events.decision))
    require(events.decision.is_unique,'One forecast per timestamp')
    out=events.copy()
    out['requested_side']=out.side
    busy=START
    accepted=[]
    for r in out.itertuples():
        if r.decision<=busy or not r.side:
            accepted.append(0)
            continue
        accepted.append(r.side)
        if r.status=='closed':busy=r.exit
        elif r.status in ('path_gap','exit_missing','exit_ambiguous','entry_ambiguous'):busy=CUT
    out['side']=accepted
    return out

