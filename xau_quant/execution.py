"""Fixed-horizon quote replay. Prices in dollars per ounce, results in bp."""
from dataclasses import dataclass
import numpy as np
import pandas as pd
from .data import development, require, CUT

@dataclass(frozen=True)
class Costs:
    latency_ms: int = 0
    timeout_ms: int = 60000
    max_gap_ms: int = 120000
    fee_bp: float = 1.5
    slip_bp: float = 0.
    max_spread_bp: float = 10000.
    def __post_init__(self):
        v=list(vars(self).values())
        require(np.isfinite(v).all() and min(v)>=0 and self.max_gap_ms>0,'Invalid cost')

class BacktestEngine:
    def __init__(self, frame, mode='tick', costs=Costs()):
        development(frame.index)
        require(mode in ('tick','bar'),'Mode')
        self.mode,self.costs=mode,costs
        self.t=frame.index
        if mode=='tick':
            self.bid,self.ask=frame.bid.to_numpy(),frame.ask.to_numpy()
            self.invalid=np.zeros(len(frame),bool)
        else:
            require(self.t.is_unique,'Duplicate bar')
            self.complete=frame.full_minutes.to_numpy(dtype=bool)
            self.bid,self.ask=frame.bid_open.to_numpy(),frame.ask_open.to_numpy()
            self.invalid=frame.ambiguous_open.to_numpy(dtype=bool)
            widths=pd.DatetimeIndex(frame.available_utc)-frame.index
            require(widths.nunique()==1 and widths[0]>pd.Timedelta(0),'Bar width')
            self.width=widths[0]
            require((self.t.floor(self.width)==self.t).all(),'Unaligned bars')
        require(np.isfinite(self.ask).all() and (self.ask>=self.bid).all() and (self.bid>0).all(),'Bad market')

    def _quote(self, order):
        ready=order+pd.Timedelta(milliseconds=self.costs.latency_ms)
        # Bar proxy executes at first opening strictly later than availability.
        k=self.t.searchsorted(ready,side='right')
        limit=pd.Timedelta(milliseconds=self.costs.timeout_ms)
        if self.mode=='bar':limit=max(limit,self.width)
        if k==len(self.t) or self.t[k]-ready>limit:return None,'missing'
        end=self.t.searchsorted(self.t[k],side='right')
        if self.invalid[k] or not ((self.bid[k:end]==self.bid[k])&(self.ask[k:end]==self.ask[k])).all():
            return None,'ambiguous'
        return k,'ok'

    def event(self, decision, horizon=30):
        decision=pd.Timestamp(decision)
        development(pd.DatetimeIndex([decision]))
        require(horizon>0,'Horizon')
        exit_order=decision+pd.Timedelta(minutes=horizon)
        if exit_order>=CUT:raise PermissionError('Label crosses final split')
        result={'decision':decision,'mode':self.mode}
        i,status=self._quote(decision)
        if i is None:return dict(result,status='entry_'+status)
        if self.t[i]>=exit_order:return dict(result,status='entry_too_late')
        if (self.ask[i]-self.bid[i])*20000/(self.ask[i]+self.bid[i])>self.costs.max_spread_bp:
            return dict(result,status='spread_rejected')
        result['entry']=self.t[i]
        j,status=self._quote(exit_order)
        if j is None:return dict(result,status='exit_'+status)
        result['exit']=self.t[j]
        gap=self.width if self.mode=='bar' else pd.Timedelta(milliseconds=self.costs.max_gap_ms)
        if (self.t[i+1:j+1]-self.t[i:j]>gap).any() or (self.mode=='bar' and not self.complete[i:j].all()):
            return dict(result,status='path_gap')
        mid=(self.bid[i]+self.ask[i])/2
        extra=2*(self.costs.fee_bp+self.costs.slip_bp)
        return dict(result,status='closed',entry_bid=self.bid[i],entry_ask=self.ask[i],
                    exit_bid=self.bid[j],exit_ask=self.ask[j],
                    long_bp=(self.bid[j]-self.ask[i])*1e4/mid-extra,
                    short_bp=(self.bid[i]-self.ask[j])*1e4/mid-extra)

    def replay(self, decisions, horizon=30):
        return pd.DataFrame([self.event(d,horizon) for d in decisions])

def r1_day(frame, day, box=5, batch_ms=1000):
    """One original London breakout event. Input contains the entire required day."""
    development(frame.index)
    require(box in (5,15) and batch_ms in (1000,5000),'R1 setting')
    start=pd.Timestamp(str(pd.Timestamp(day).date())+' 08:00',tz='Europe/London').tz_convert('UTC')
    development(pd.DatetimeIndex([start]))
    step=pd.Timedelta(minutes=box)
    lo,end=start-6*step,start+pd.Timedelta(hours=3)
    x=frame[(frame.index>=lo)&(frame.index<end)]
    mid=(x.ask+x.bid)/2
    def gap(left,right):
        t=x.index[(x.index>=left)&(x.index<right)]
        return np.diff(np.r_[left.value,t.as_unit('ns').asi8,right.value]).max()>120_000_000_000
    if gap(lo,start):return {'status':'box_gap'}
    prior=mid[mid.index<start]
    hi,low=prior.max(),prior.min()
    if hi<=low:return {'status':'no_range'}
    cross=mid[(mid.index>=start)&((mid>hi)|(mid<low))]
    if cross.empty:return {'status':'search_gap' if gap(start,end) else 'no_signal'}
    br=cross.index[0]
    if gap(start,br+pd.Timedelta('1ms')):return {'status':'search_gap'}
    same=cross.loc[[br]]
    if same.max()>hi and same.min()<low:return {'status':'ambiguous_trigger'}
    sign=1 if same.iloc[0]>hi else -1
    close=start+((br-start)//step+1)*step
    if close>=end:return {'status':'too_late'}
    if gap(br,close):return {'status':'confirmation_gap'}
    last=mid.loc[mid.index<close].index[-1]
    if len(x.loc[[last],['bid','ask']].drop_duplicates())!=1:return {'status':'ambiguous_close'}
    price=mid.loc[[last]].iloc[0]
    if (sign==1 and price<low) or (sign==-1 and price>hi):return {'status':'opposite_break'}
    return dict(status='signal',direction=-sign if low<=price<=hi else sign,
                decision=close+pd.Timedelta(milliseconds=batch_ms),trigger=br,
                width_bp=(hi-low)*10000/price,break_side=sign)

def performance(events, side):
    """Single non-overlapping one-unit exposure. Never assume a missing exit was flat."""
    side=np.asarray(side)
    require(len(side)==len(events) and np.isin(side,[-1,0,1]).all(),'Directions')
    development(pd.DatetimeIndex(events.decision))
    active=events.loc[side!=0].copy()
    active['side']=side[side!=0]
    valid=active[active.status=='closed']
    unresolved=len(active)-len(valid)
    stats=dict(opportunities=len(events),active=len(active),closed=len(valid),unresolved=unresolved)
    if unresolved or valid.empty:return stats
    require((valid.entry.iloc[1:].to_numpy()>valid.exit.iloc[:-1].to_numpy()).all(),'Overlapping exposure')
    ret=np.where(valid.side==1,valid.long_bp,valid.short_bp)
    require(np.isfinite(ret).all(),'Invalid returns')
    curve=np.r_[0,np.cumsum(ret)]
    return dict(stats,net_bp=float(ret.sum()),mean_bp=float(ret.mean()),
                max_drawdown_bp=float((np.maximum.accumulate(curve)-curve).max()))

