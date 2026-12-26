"""Research orchestration. No live broker or holdout route."""
from dataclasses import dataclass
import numpy as np
import pandas as pd
from .data import development,require,CUT,START
from .factors import FormulaPool,asof_features
from .execution import BacktestEngine,Costs,r1_day,performance
from .models import make,decide

@dataclass(frozen=True)
class Experiment:
    model:str='ridge'
    mode:str='tick'
    box:int=5
    horizon:int=30
    batch_ms:int=1000
    threshold:float=0.
    mine:bool=False
    def __post_init__(self):
        require(self.box in (5,15) and self.mode in ('tick','bar') and self.horizon in (15,30,60)
                and self.batch_ms in (1000,5000) and self.threshold>=0,'Invalid experiment')

def build_events(ticks,bars,dates,config=Experiment(),costs=Costs()):
    """Pass one month of ticks plus warm-up bars. Returns admission log, X and event ledger."""
    development(ticks.index)
    engine=BacktestEngine(ticks if config.mode=='tick' else bars[1],config.mode,costs)
    log=[]
    for day in dates:
        start=pd.Timestamp(day,tz='Europe/London').tz_convert('UTC')
        t=ticks.loc[start:start+pd.Timedelta('13h')]
        if t.empty:
            development(pd.DatetimeIndex([start]))
            log.append(dict(day=day,status='no_data'))
            continue
        log.append(dict(day=day,**r1_day(t,day,config.box,config.batch_ms)))
    log=pd.DataFrame(log)
    if not log.status.eq('signal').any():return log,pd.DataFrame(),pd.DataFrame()
    sig=log[log.status=='signal'].set_index('decision')
    require(sig.index.is_unique,'Duplicate event')
    x=asof_features(sig.index,bars).join(sig[['width_bp','break_side','direction']])
    ledger=engine.replay(sig.index,config.horizon).set_index('decision',drop=False)
    return log,x,ledger

def monthly_folds(first='2021-01',last='2025-12'):
    for p in pd.period_range(first,last,freq='M'):
        a=p.start_time.tz_localize('UTC')
        b=(p+1).start_time.tz_localize('UTC')
        require(START<a<b<=CUT,'Invalid fold')
        yield a,b

def split(x,ledger,a,b):
    development(x.index)
    require(x.index.is_unique and x.index.equals(ledger.index) and
            pd.DatetimeIndex(ledger.decision).equals(x.index) and START<a<b<=CUT,'Bad fold')
    closed=ledger.status.eq('closed')
    if 'exit' not in ledger:raise ValueError('No closed events')
    require(((ledger.exit[closed]>ledger.decision[closed])&(ledger.exit[closed]<CUT)).all(),'Label boundary')
    train=closed&(x.index<a)&(ledger.exit<a)&x.notna().all(axis=1)
    valid=(x.index>=a)&(x.index<b)
    return train,valid

def run_walk_forward(x,ledger,folds,config=Experiment(),params=None,*,allow_fit=False):
    if not allow_fit:raise PermissionError('Training disabled by default')
    outputs=[]
    previous=START
    for a,b in folds:
        require(a>=previous,'Overlapping windows')
        previous=b
        train,valid=split(x,ledger,a,b)
        if not valid.any():continue
        require(train.sum()>=20,'Insufficient history')
        xt=x.loc[train]
        yt=ledger.loc[train,['long_bp','short_bp']]
        require(np.isfinite(yt.values).all(),'Invalid label')
        ok=valid&x.notna().all(axis=1)
        xv=x.loc[ok]
        selector=None
        if config.mine:
            selector=FormulaPool().fit(xt,yt.long_bp-yt.short_bp)
            xt,xv=selector.transform(xt),selector.transform(xv)
        model=make(config.model,**(params or {}))
        model.fit(xt,yt)
        result=ledger.loc[valid].copy()
        result['side']=0
        result['features_missing']=~ok.loc[valid]
        if len(xv):result.loc[xv.index,'side']=decide(model.predict(xv),config.threshold)
        result['fold']=str(a)
        result['factors']=str(selector.selected if selector else list(xt.columns))
        outputs.append(result)
    require(bool(outputs),'No evaluation events')
    events=pd.concat(outputs)
    return events,performance(events,events.side)

def tune(objective,trials=5,*,allow_search=False):
    if not allow_search:raise PermissionError('Search disabled by default')
    import optuna
    require(1<=trials<=100,'Search budget')
    study=optuna.create_study(direction='maximize',sampler=optuna.samplers.TPESampler(seed=17))
    study.optimize(objective,n_trials=trials)
    return study


