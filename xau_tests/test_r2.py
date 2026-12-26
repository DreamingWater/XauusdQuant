import numpy as np
import pandas as pd
from xau_quant.r2data import paths
from xau_quant.r2fit import train,closed,cutoff

def sim(t,p):
    b=np.array(p)
    return paths(np.array(t),b,b+2,np.array([0]),np.array([10.])).iloc[0]

def test_trigger_next_and_duplicate():
    r=sim([0,1,2,2,3],[90000,100000,100200,100200,100151])
    assert r.Lentry==1 and r.Lexit==3 and r.Lreason=='tp' and r.Sreason=='sl'
    assert np.isclose(r.Lbp,149*1e4/100001-3)

def test_gap_and_timeout():
    assert sim([1,130000],[100000,100300]).Lstatus==3
    assert sim([61000,62000],[100000,100300]).Lstatus==1
    assert sim([1,2,70000],[100000,99700,100300]).Lstatus==2

def test_reverse_stop():
    r=sim([1,2,3],[100000,99700,100300])
    assert r.Lreason=='sl' and r.Sreason=='tp' and r.Lbp>0

def test_purge():
    a=cutoff(2022)
    y=pd.DataFrame(dict(Lstatus=0,Sstatus=0,Lexit=1,Sexit=1),index=a-pd.to_timedelta([32,31,30],unit='min'))
    assert closed(y,a).tolist()==[True,False,False]

def test_two_targets():
    v=np.random.default_rng(17).normal(size=(500,5)).astype('f4')
    _,p=train(v,v[:,:2],v[:10],4)
    assert p.shape==(10,2) and np.isfinite(p).all()
