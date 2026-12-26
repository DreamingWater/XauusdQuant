import numpy as np,pandas as pd
from xau_quant.r1data import quotes,micro5
from xau_quant.r1fit import rank_ic,factor_search,predict_states
from xau_quant.r1risk import select,metrics,bootstrap
from xau_quant.regime import States
from xau_quant.opportunities import micro
from xau_quant.execution import BacktestEngine
from xau_tests.test_framework import fixture
def test_equivalent():
    x,_=fixture()
    t=x.index.as_unit('ms').asi8
    b=np.rint(x.bid*1000).astype(int).values
    a=b+250
    x.bid=b/1000;x.ask=a/1000
    d=t[::73]+1000
    for h in [15,30,60]:
        z=quotes(t,b,a,d,h)
        e=BacktestEngine(x).replay(pd.to_datetime(d,unit='ms',utc=True),h)
        ok=e.status=='closed'
        assert np.array_equal(z[:,0]==0,ok)
        assert np.allclose(z[ok,3:],e.loc[ok,['long_bp','short_bp']])
    assert np.allclose(micro5(t,b,a),micro(x))
def test_filter_ic():
    rng=np.random.default_rng(7)
    f=pd.DataFrame(rng.normal(size=(500,10)),index=pd.date_range('2018',periods=500,freq='5min',tz='UTC'))
    s=States('hmm').fit(f)
    assert np.allclose(s.transform(f),predict_states(s,f))
    assert rank_ic(f[0],f[0])==1
    assert len(factor_search(f,f[0].values)[0].selected)==8
def test_risk():
    idx=pd.date_range('2021',periods=10,freq='5min',tz='UTC')
    d=pd.DataFrame(dict(main_status=0,main_entry=idx.as_unit('ms').asi8+1,main_exit=idx.as_unit('ms').asi8+1800001,main_buy=5.,main_sell=-13.),index=idx)
    x=select(d,np.ones(len(d)))
    assert len(x)==2 and metrics(x,idx.normalize().unique())['net_bp']==10
    assert select(d,np.ones(10),extra=3,spread=2).bp.sum()==2
    assert np.allclose(bootstrap(np.ones(60)),60)

