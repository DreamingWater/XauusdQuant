import pandas as pd,numpy as np
from xau_quant.r8study import attach,financing,orders
def test_asof():
    f=pd.DataFrame({'real10':[1.,2.]},index=pd.to_datetime(['2024-03-08','2024-03-11']))
    i=pd.to_datetime(['2024-03-09 10:59','2024-03-09 11:00','2024-03-12 09:59','2024-03-12 10:00','2024-03-20 10:00'],utc=True)
    assert np.allclose(attach(f,i).real10,[np.nan,1,1,2,np.nan],equal_nan=True)
def test_cost():
    assert financing(5,0,-1)==0
    assert np.isclose(financing(5,3,-1),-900/365)
    assert np.isclose(financing(5,3,1),2100/365)
def test_risk():
    t=pd.DataFrame(dict(bill=[2]*4,plan=[0]*4))
    pred=np.array([[8,10,2],[-8,10,2],[6,10,2],[0,10,2.]])
    assert orders(t,pred,.15).tolist()==[1,-1,0,0]
    assert orders(t,pred,0).tolist()==[1,-1,1,0]

