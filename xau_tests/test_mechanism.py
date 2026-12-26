import numpy as np,pandas as pd
from xau_quant.mech_eval import pnl,paths,match,q
def test_pnl_and_misses():
    ix=pd.date_range('2018-11-01',periods=14,tz='UTC',freq='5min')
    g=pd.DataFrame({'when':ix.as_unit('ms').asi8+15,'bid':9999.,'ask':10001.},index=ix)
    g.iloc[12:,1:]+=10
    side=np.array([1,-1])
    v=pnl(g,g,ix[:2],side,1)
    assert np.allclose(v['net'],[5,-15])
    assert np.allclose(paths(g,ix[:2],side,1)['p60'],v['net'])
    assert pnl(g.iloc[:-1],g,ix[:2],side,1)['status'].tolist()==[0,2]
def test_first_and_matching():
    ix=pd.date_range('2023-03-01',periods=4,tz='UTC',freq='D')
    z=pd.DataFrame(dict(I=[1,0,0,-1],vol=[1,1.2,4,1],price=1,spread0=1,move=1,silver=1,state=1),index=ix)
    x=match(z,'I')
    assert x.control.iloc[0]==ix[1] and pd.isna(x.control.iloc[1])
def test_lag():
    x=pd.Series(np.arange(550.))
    before=q(x,.95).iat[-1]
    x.iat[-1]=1e9
    assert q(x,.95).iat[-1]==before

