import numpy as np,pandas as pd
from xau_quant.r4external import align,NY
from xau_quant.r4data import allowed
from xau_quant.r4eval import thresholds,make_side
from xau_quant.r4fit import trainmask,cutoff
from xau_quant.r4mine import candidates,compute,ranks

def test_dst_and_no_same_day():
    f=pd.DataFrame({'x':[1.,2.]},index=pd.to_datetime(['2021-03-12','2021-03-15']))
    t=pd.DatetimeIndex(['2021-03-13 10:59','2021-03-13 11:00','2021-03-16 09:59','2021-03-16 10:00','2021-03-23 11:00'],tz='UTC')
    x,clock=align(f,t)
    assert np.allclose(x.x,[np.nan,1,1,2,np.nan],equal_nan=True)
    f.iloc[1,0]=100.
    assert align(f,t)[0].iloc[2,0]==1.

def test_cutoff_and_rollover():
    a=cutoff(2025)
    t=a-pd.to_timedelta([242,241,240],unit='min')
    y=pd.DataFrame(dict(status=0,exit=0),index=t)
    assert trainmask(y,a,240).tolist()==[True,False,False]
    ix=pd.DatetimeIndex(['2025-12-31 17:00','2025-12-31 18:00','2025-12-31 23:00'],tz='UTC')
    assert allowed(ix,240).tolist()==[True,False,False]
def test_history_only():
    s=np.arange(2000)-1000
    y=pd.DataFrame(dict(buy=np.ones(2000)*10,sell=np.ones(2000)*-2,exit=1))
    keep=np.arange(2000)<1500
    a=thresholds(s,y,keep)
    y.loc[~keep,'buy']=1e10
    assert a==thresholds(s,y,keep)
    a.update(buy_n=101,sell_n=101,buy_ev=1,sell_ev=-1)
    raw,cal=make_side(np.array([-2000,0,2000]),True,a)
    assert raw.tolist()==[-1,0,1] and cal.tolist()==[0,0,1]
def test_rank_and_instant():
    x=pd.DataFrame(dict(a=[1,2,3],b=[-1,0,1]))
    assert np.allclose(compute(x,('scaled','a','b')),[.5,2,1.5])
    assert np.isclose(ranks(x.a)@ranks(x.b),1)
def test_missing_external_stays_missing():
    x=pd.DataFrame(dict(a=[1,2,3],b=[np.nan,2.,1.]))
    assert np.isnan(compute(x,('cross','a','b'))[0])
