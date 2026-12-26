import numpy as np,pandas as pd
from xau_quant.r7quotes import snap
from xau_quant.r7study import factors,execute,summary
def test_snap():
    t=np.array([1000,1001,61001])
    z=snap(t,t,t+1,np.array([1000,1001,61001]))
    assert z.when.iloc[:2].tolist()==[1001,61001] and np.isnan(z.when.iloc[2])
def test_historical():
    p=pd.Series(np.arange(1.,51))
    assert (factors(p).iloc[:18]==0).all().all()
    assert factors(p).iloc[-1].X==1
    p.iloc[-1]=1
    assert factors(p).iloc[-1].X==-1
    pd.testing.assert_frame_equal(factors(p)[:-1],factors(p[:-1]))
def test_execution():
    i=pd.date_range('2020-01-01',periods=3,tz='UTC')
    g=pd.DataFrame(dict(due=i,side=[1,-1,1],entry=1,eb=9999,ea=10001,days=3),index=i)
    y=execute(g,pd.DataFrame(dict(when=5,bid=10009,ask=10011),index=i[:2]))
    assert y.bp.iloc[:2].tolist()==[-1,-21]
    assert np.isnan(y.bp.iloc[-1]) and y.status.iloc[-1]==2
    s=summary(y,2020,2024)
    assert not s['passed'] and s['long_only']==-2 and s['unknown']==1

