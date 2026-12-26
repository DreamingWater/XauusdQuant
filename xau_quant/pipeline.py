"""Monthly preparation for future research. The CLI never calls this module."""
import pandas as pd
from .data import START,CUT,require
from .research import build_events

def prepare_month(catalog,month,config,costs):
    period=pd.Period(month,freq='M')
    a=period.start_time.tz_localize('UTC')
    b=(period+1).start_time.tz_localize('UTC')
    if a<START or b>CUT:raise PermissionError('Training months only')
    ticks=catalog.ticks(str(period))
    bars={n:catalog.bars(n,max(START,a-pd.Timedelta(days=1)),b) for n in (1,5,15)}
    days=pd.bdate_range(period.start_time,period.end_time).date
    return build_events(ticks,bars,days,config,costs)

def prepare_development(catalog,config,costs,*,enabled=False):
    if not enabled:raise PermissionError('Real replay disabled by default')
    logs,xs,events=[],[],[]
    for p in pd.period_range('2016-01','2025-12',freq='M'):
        log,x,ledger=prepare_month(catalog,p,config,costs)
        logs.append(log)
        if len(x):
            xs.append(x)
            events.append(ledger)
    require(bool(xs),'No events')
    x=pd.concat(xs)
    ledger=pd.concat(events)
    require(x.index.is_unique and x.index.is_monotonic_increasing and x.index.equals(ledger.index),'Event ordering')
    return pd.concat(logs,ignore_index=True),x,ledger

