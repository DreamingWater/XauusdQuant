import pandas as pd
import numpy as np
import pytest
from xau_quant.data import Catalog,CUT
from xau_quant.execution import BacktestEngine,Costs,performance
from xau_quant.research import Experiment,run_walk_forward,split,monthly_folds
from xau_quant.pipeline import prepare_month,prepare_development
from xau_quant.factors import FormulaPool
from xau_tests.test_framework import fixture,synthetic

def test_real_loader_only():
    c=Catalog()
    t=c.ticks('2016-01')
    assert len(t)==2986909 and t.index.is_monotonic_increasing
    assert t.bid.iloc[0]==1062.341
    for n,count in [(1,1380),(5,276),(15,92)]:
        b=c.bars(n,'2016-01-04T00:00Z','2016-01-05T00:00Z')
        assert len(b)==count
    with pytest.raises(PermissionError):prepare_month(c,'2026-01',Experiment(),Costs())
    with pytest.raises(PermissionError):prepare_development(c,Experiment(),Costs())

def test_mock_catalog():
    t,b=fixture()
    class Mock:
        def ticks(self,month):return t
        def bars(self,n,start,end):return b[n]
    log,x,e=prepare_month(Mock(),'2024-02',Experiment(),Costs())
    assert len(log)==21 and len(x)==len(e)==1
    assert log.status.eq('no_data').sum()==20

def test_decision_times():
    t,b=fixture()
    d=t.index[0]
    assert BacktestEngine(t,costs=Costs(max_spread_bp=.1)).event(d)['status']=='spread_rejected'
    b[1].iloc[5,b[1].columns.get_loc('full_minutes')]=False
    assert BacktestEngine(b[1],'bar').event(d)['status']=='path_gap'
    b[1].iloc[1,b[1].columns.get_loc('ambiguous_open')]=True
    assert BacktestEngine(b[1],'bar').event(d)['status']=='entry_ambiguous'
    dupe=pd.concat([t.iloc[:182],t.iloc[[181]]+1,t.iloc[182:]])
    assert BacktestEngine(dupe).event(d)['status']=='exit_ambiguous'

def test_leakage():
    x,y=synthetic()
    a,b=next(monthly_folds())
    cfg=Experiment(mine=True)
    out,_=run_walk_forward(x,y,[(a,b)],cfg,allow_fit=True)
    y.loc[a:,'long_bp']=10**6
    altered,_=run_walk_forward(x,y,[(a,b)],cfg,allow_fit=True)
    pd.testing.assert_frame_equal(out[['side','factors']],altered[['side','factors']])
    y.iloc[0,y.columns.get_loc('exit')]=CUT
    with pytest.raises(ValueError):split(x,y,a,b)

def test_formula_pool():
    x,y=synthetic()
    x['dupe']=x[0]
    pool=FormulaPool(k=4,limit=20).fit(x,y.long_bp)
    assert len(pool.scores)<=20 and 1<=len(pool.selected)<=4
    assert not any(spec==('identity','dupe','dupe') for spec in pool.selected)
    assert all(s.isidentifier() for s in pool.transform(x).columns)
    with pytest.raises(ValueError):FormulaPool().fit(x,y.long_bp*0)

def test_metrics():
    x,e=synthetic()
    a=e.iloc[:3].copy()
    a['long_bp']=[4,-6,1]
    stats=performance(a,[1,1,1])
    assert stats['net_bp']==-1 and stats['max_drawdown_bp']==6
    a.iloc[0,a.columns.get_loc('exit')]=a.exit.iloc[-1]
    with pytest.raises(ValueError):performance(a,[1,1,1])

