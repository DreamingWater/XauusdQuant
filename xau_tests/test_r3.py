import pandas as pd,numpy as np
from xau_quant.r3data import endpoint
from xau_quant.r3fit import fitmask,cutoff
from xau_quant.r3cal import timing,scores,result
from xau_quant.r3eval import trade

def test_schedule_does_not_need_path():
    t=np.array([0,1,900000,900013])
    b=np.array([90000,100000,99900,100150])
    x=endpoint(t,b,b+10,np.array([0]),15).iloc[0]
    assert x.gap and x.status==0 and x.entry==1 and x.exit==900013
    assert np.isclose(x.buy,140*10000/100005-3)
    assert np.isclose(x.sell,-160*10000/100005-3)

def test_no_fabricated_exit():
    t=np.array([1,960001]);b=np.array([50000,50500])
    z=endpoint(t,b,b+3,np.array([0,2]),15)
    assert list(z.status)==[2,1] and z.buy.isna().all()

def sample():
    ix=pd.date_range('2021-01-01',periods=8,freq='5min',tz='UTC')
    z=pd.DataFrame(dict(up=.6,opportunity=.75,rawL=2.,rawS=-5.,risk=10.,state=2,remainL=-3.,remainS=3.,raw=2.,cal=1.),index=ix)
    for k,m in [('main',30),('short',15)]:
        z[k+'_status']=0
        z[k+'_entry']=ix.as_unit('ms').asi8+5
        z[k+'_exit']=z[k+'_entry']+m*60000
        z[k+'_gap']=False
        z[k+'_buy']=float(m)
        z[k+'_sell']=-float(m)
    return z

def test_no_future_entry():
    z=sample();v=scores(z);s=v.side.values
    assert timing(z,s).tolist()==[True]*5+[False]*3
    z.loc[z.index[3],'remainL']=10
    pd.testing.assert_frame_equal(v,scores(z))
    assert not timing(z,s)[0] and timing(z,s)[1]
    assert result(z,s,timing(z,s))[0]==30

def test_strict_quarantine():
    z=sample();z.loc[z.index[0],'short_gap']=True
    normal=trade(z,np.ones(8));strict=trade(z,np.ones(8),strict=True)
    assert len(normal)==2 and normal.bp.sum()==30
    assert len(strict)==1 and strict.status.iloc[0]==3 and strict.bp.isna().all()

def test_time_purge():
    z=sample()
    assert fitmask(z,z.index[0]+pd.Timedelta(minutes=31)).sum()==0
    assert fitmask(z,z.index[0]+pd.Timedelta(minutes=32)).sum()==1
    z.loc[z.index[0],'main_status']=1
    assert fitmask(z,z.index[0]+pd.Timedelta(minutes=32)).sum()==0
