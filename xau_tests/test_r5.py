import numpy as np,pandas as pd
from xau_quant.r5data import schedule,detect
from xau_quant.r5fit import fit,predict,summarize,targets,closed,cutoff

def test_event_start():
    ix=pd.date_range('2021-01-01 11:00',periods=38,freq='5min',tz='UTC')
    k=schedule(ix,np.ones(len(ix),bool),60,np.zeros(len(ix)))
    assert np.flatnonzero(k).tolist()==[0,13,26]
    s=np.zeros(len(ix));s[13]=2
    assert np.flatnonzero(schedule(ix,k,60,s)).tolist()==[0,13]
def test_causal_break():
    ix=pd.date_range('2022-02-02 11:00',periods=25,freq='5min',tz='UTC')
    b=pd.DataFrame(dict(full_minutes=True,ambiguous_close=False,same_ms_conflict=False,bid_close=1700.,
        bid_open=1700.,ask_close=1700.1,bid_high=1701.,bid_low=1699.,available_utc=ix+pd.Timedelta(minutes=5)),index=ix)
    b.iloc[16,b.columns.get_loc('bid_high')]=1703.
    b.iloc[17,b.columns.get_loc('bid_low')]=1696.
    b.iloc[17,b.columns.get_loc('bid_close')]=1697.
    b.iloc[17,b.columns.get_loc('ask_close')]=1697.1
    z=detect(b)
    assert z.family.iloc[16]==2 and z.impulse.iloc[16]==1
    assert z.family.iloc[17]==1 and z.impulse.iloc[17]==-1
    pd.testing.assert_frame_equal(z.iloc[:18],detect(b.iloc[:18]))
def test_empirical_quantiles():
    p=np.array([[.05,.25,.4,.30]])
    a=summarize(p,np.array([-4.,-1.,0.,2.]))[0]
    assert np.allclose(a,[.15,.3,.6,.45,.3,.3,-1,0,2,-2.5])
def test_independent_leaf_outcomes():
    rng=np.random.default_rng(2)
    x=rng.normal(size=(1200,6)).astype('f4')
    mask=np.arange(1200)<600
    r=np.where(mask,rng.normal(size=1200),.5)
    a=predict(fit(x,r,mask,9),x[:12])
    assert np.allclose(a[:,0],.5) and np.allclose(a[:,1],1.)
def test_boundary():
    a=cutoff(2024)
    y=pd.DataFrame(dict(status=0,exit=0),index=a-pd.to_timedelta([62,61,60],unit='min'))
    assert closed(y,a,60).tolist()==[True,False,False]

def test_decisions_before_execution():
    from xau_quant.r5eval import entry
    x=pd.DataFrame(dict(buy_ev=[.1,.2,.15,.1,-.1],sell_ev=[.2,.1,.15,.3,-.05],
        buy_q10=-1,sell_q10=[-1,-3,-1,-2.1,-1],buy_up=.2,sell_up=.5,buy_down=.25,sell_down=.2))
    side,mean,primary=entry(x)
    assert side.tolist()==[-1,1,0,-1,-1]
    assert mean.tolist()==[-1,1,0,-1,0]
    assert primary.tolist()==[-1,0,0,0,0]
def test_causal_calibration():
    from xau_quant.r5eval import calibrate
    t=pd.date_range('2020-10-01',periods=190,freq='D',tz='UTC')
    y=pd.DataFrame(dict(status=0,exit=t.as_unit('ms').asi8+3600001,buy=2.,sell=-8.),index=t)
    s=np.ones(len(y))
    a,_=calibrate(y,60,s)
    y.loc['2021-01-01':,'buy']=-100
    b,_=calibrate(y,60,s)
    assert np.array_equal(a[:123],b[:123]) and b[-1]==0 and a[-1]==1
def test_disjoint():
    from xau_quant.r5fit import dataset
    for key,h in [('event60',60),('event30',30),('event240',240),('grid60',60)]:
        z=dataset(key)
        assert np.all(np.diff(z.index.as_unit('ms').asi8)>(h+1)*60000)
        assert np.all(z.exit[z.status==0]<(z.index[z.status==0].as_unit('ms').asi8+(h+1)*60000+1))
