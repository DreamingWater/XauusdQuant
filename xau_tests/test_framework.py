import numpy as np
import pandas as pd
import pytest
from xau_quant.data import Catalog,development,CUT
from xau_quant.execution import Costs,BacktestEngine,r1_day,performance
from xau_quant.factors import FormulaPool,features,asof_features
from xau_quant.models import make,decide,SequenceNet,register
from xau_quant.research import Experiment,build_events,monthly_folds,split,run_walk_forward,tune

def fixture(day='2024-02-05'):
    index=pd.date_range(day+' 05:00',day+' 13:00',freq='10s',tz='Europe/London').tz_convert('UTC')
    rel=(index-pd.Timestamp(day+' 08:00',tz='Europe/London')).total_seconds().to_numpy()
    bid=2000+.5*np.sin(rel/80)+(rel>=0)*2
    t=pd.DataFrame({'bid':bid,'ask':bid+.25},index=index)
    frames={}
    for n in (1,5,15):
        g=t.groupby(index.floor(f'{n}min'))
        b=g.agg(['first','max','min','last'])
        b.columns=[k+'_'+v for k in ('bid','ask') for v in ('open','high','low','close')]
        b['ticks']=g.size()
        b['available_utc']=b.index+pd.Timedelta(minutes=n)
        b['full_minutes']=b.ticks==6*n
        b['ambiguous_open']=b['ambiguous_close']=False
        frames[n]=b
    return t,frames

@pytest.mark.parametrize('day',['2024-02-05','2024-07-08'])
@pytest.mark.parametrize('mode',['bar','tick'])
@pytest.mark.parametrize('box',[5,15])
def test_pipeline(day,mode,box):
    t,b=fixture(day)
    l,x,e=build_events(t,b,[day],Experiment(mode=mode,box=box))
    assert l.status.iloc[0]=='signal' and x.notna().all().all()
    assert x.index[0].tz_convert('Europe/London').minute==box
    assert e.status.iloc[0]=='closed' and e.entry.iloc[0]>x.index[0]
    assert e.exit.iloc[0]>x.index[0]+pd.Timedelta(minutes=30)
    assert performance(e,[1])['closed']==1

def test_bounds():
    for method in [lambda:Catalog().ticks('2026-01'),lambda:Catalog().bars(1,CUT,CUT+pd.Timedelta('1D')),
                   lambda:development(pd.DatetimeIndex([CUT]))]:
        with pytest.raises(PermissionError):method()
    assert len(list(monthly_folds()))==60
    with pytest.raises(ValueError):list(monthly_folds(last='2026-01'))
    with pytest.raises(PermissionError):run_walk_forward(None,None,None)
    with pytest.raises(PermissionError):tune(None)
    t,_=fixture()
    with pytest.raises(PermissionError):BacktestEngine(t).event(CUT-pd.Timedelta('1min'))
    with pytest.raises(ValueError):BacktestEngine(t.iloc[::-1])
    with pytest.raises(ValueError):Costs(slip_bp=-1)

def test_costs_and_failures():
    t,_=fixture()
    d=t.index[10]
    e=BacktestEngine(t).event(d)
    assert e['entry']==t.index[11]
    assert np.isclose(e['long_bp']+e['short_bp'],-.5*1e4/(e['entry_bid']+.125)-6)
    stress=BacktestEngine(t,costs=Costs(slip_bp=1)).event(d)
    assert np.isclose(e['long_bp']-stress['long_bp'],2)
    assert BacktestEngine(t,costs=Costs(latency_ms=10000)).event(d)['entry']==t.index[12]
    assert BacktestEngine(t.iloc[:11]).event(d)['status']=='entry_missing'
    assert BacktestEngine(t.iloc[:20]).event(d)['status']=='exit_missing'
    assert BacktestEngine(t.drop(t.index[25:40])).event(d)['status']=='path_gap'
    dup=pd.concat([t.iloc[:12],t.iloc[[11]]+1,t.iloc[12:]])
    assert BacktestEngine(dup).event(d)['status']=='entry_ambiguous'
    assert 'net_bp' not in performance(pd.DataFrame([dict(decision=d,status='exit_missing')]),[1])

def test_causality():
    t,b=fixture()
    d=r1_day(t,'2024-02-05')['decision']
    modified=t.copy()
    modified.loc[modified.index>d,'bid']-=100
    assert r1_day(t,'2024-02-05')==r1_day(modified,'2024-02-05')
    ix=pd.DatetimeIndex([d])
    before=asof_features(ix,b)
    for f in b.values():f.loc[f.available_utc>d,'bid_close']=9999
    pd.testing.assert_frame_equal(before,asof_features(ix,b))
    missing=b[1].drop(d.floor('min')-pd.Timedelta('1min'))
    assert asof_features(ix,{1:missing}).isna().all().all()
    assert r1_day(t.drop(t.between_time('07:40','07:45').index),'2024-02-05')['status']=='box_gap'

def synthetic():
    idx=pd.date_range('2020-11-01',periods=115,tz='UTC')
    x=pd.DataFrame(np.random.default_rng(0).normal(size=(len(idx),5)),index=idx)
    y=pd.DataFrame(dict(decision=idx,entry=idx+pd.Timedelta('1s'),exit=idx+pd.Timedelta('1h'),
             long_bp=x[0]-1,short_bp=-x[0]-1,status='closed'),index=idx)
    return x,y

@pytest.mark.parametrize('model',['ridge','lightgbm','xgboost','ensemble'])
def test_synthetic_models(model):
    x,y=synthetic()
    a,b=next(monthly_folds())
    y.loc[a-pd.Timedelta('1D'),'exit']=a
    train,valid=split(x,y,a,b)
    assert not train.loc[a-pd.Timedelta('1D')] and not (train&valid).any()
    e,stats=run_walk_forward(x,y,monthly_folds(last='2021-02'),Experiment(model=model,mine=True),allow_fit=True)
    assert len(e)==54 and stats['unresolved']==0
    assert decide([[0,0],[1,1],[-1,2],[1,0]]).tolist()==[0,0,-1,1]

def test_plugins():
    import torch
    for name in ['lstm','transformer']:
        with torch.no_grad():assert SequenceNet.build(3,name).eval()(torch.zeros(2,8,3)).shape==(2,2)
    with pytest.raises(ValueError):register('ridge',lambda:None)
    with pytest.raises(ValueError):make('fake')
    study=tune(lambda t: -t.suggest_float('x',-1,1)**2,2,allow_search=True)
    assert len(study.trials)==2

