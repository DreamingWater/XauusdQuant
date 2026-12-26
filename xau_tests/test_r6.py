import numpy as np,pandas as pd
from xau_quant.r6execute import simulate,lock
from xau_quant.r6signals import blackouts,calendar
from xau_quant.r6ml import choose

def run(t,b,s=1,limit=np.nan,guard=95,expiry=900000):
    t=np.array(t,dtype='int64');b=np.array(b,dtype='int32')
    gaps=np.r_[np.flatnonzero(np.diff(t)>120000)+1,len(t)]
    return simulate(t,b,b+100,gaps,0,s,60,limit,guard,expiry,5.,5.)

def test_wool_ask_and_first_after_trigger():
    a=run([0,1,2,3,3,4],[99000,99950,99900,105000,105000,104700],limit=100.)
    assert a[:3]==(0,2,4) and a[-1]=='tp' and np.isclose(a[3],4700*10000/99950-3)
def test_short_loss_and_guard():
    a=run([1,2,3,4],[99000,100000,105000,105100],-1,100.,108.)
    assert a[:3]==(0,2,4) and a[-1]=='sl' and a[3]<0
    assert run([1,2],[99000,111000],-1,100.,108.)[-1]=='invalidated'
def test_timeout_and_exclusion():
    assert run([1,120002,120005],[100000,100000,106000])[0]==3
    assert run([1,120002,120005],[103000,100000,99000],limit=100.)[0]==4
    assert run([1,30000],[101000,99000],limit=100.,expiry=30000)[-1]=='expired'
def test_news_clock():
    e=calendar()
    ix=pd.DatetimeIndex(['2024-06-07 10:00','2024-06-07 12:30','2024-06-07 13:01','2024-12-06 13:30'],tz='UTC')
    assert blackouts(ix,60,e).tolist()==[False,True,False,True]
def test_lock():
    ix=pd.date_range('2022-03-01',periods=50,freq='5min',tz='UTC')
    time=np.full(50,60);time[0]=105
    assert lock(ix,time).tolist()==[0,22,35,48]
def test_quarter():
    ix=pd.date_range('2021-01-01',periods=730,tz='UTC')
    _,pick,_=choose(np.arange(730),np.full(730,-2.),ix,pd.Timestamp('2023-01-01',tz='UTC'))
    assert pick=='cash'
    _,pick,_=choose(np.arange(730),np.full(730,2.),ix,pd.Timestamp('2023-01-01',tz='UTC'))
    assert pick=='all'
