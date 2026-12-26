import pandas as pd
import numpy as np
import pytest
from xau_tests.test_framework import fixture
from xau_quant.opportunities import candidates,single_position,month_samples
from xau_quant.regime import States
from xau_quant.discovery import discover
from xau_quant.sequences import windows
from xau_quant.data import Catalog

def sample():
    t,frames=fixture()
    x,y=candidates(t,frames,t.index.min(),t.index.max())
    return x,y,[(t.index[2400],t.index[-1])]

def test_samples():
    x,y,folds=sample()
    assert len(x)==len(y) and len(x.columns)>=65 and x.notna().all(axis=1).sum()>40
    t,b=fixture()
    cut=x.index[52]
    t.loc[t.index>cut,'ask']+=2
    for f in b.values():f.loc[f.available_utc>cut,'ask_close']+=20
    changed,_=candidates(t,b,t.index.min(),t.index.max())
    pd.testing.assert_frame_equal(x.loc[:cut],changed.loc[:cut])
    with pytest.raises(PermissionError):month_samples(Catalog(),'2026-01')
    with pytest.raises(PermissionError):discover(x,y,folds)

@pytest.mark.parametrize('kind',['gmm','hmm'])
def test_filter(kind):
    x,_,_=sample()
    x=x.dropna().iloc[:,:4]
    s=States(kind,2).fit(x.iloc[:35])
    p=s.transform(x)
    assert np.allclose(p.sum(axis=1),1)
    pd.testing.assert_frame_equal(s.transform(x.iloc[:45]),p.iloc[:45])

@pytest.mark.parametrize('model',['catboost','ridge','lstm','transformer'])
def test_chain(model):
    x,y,folds=sample()
    events,stats,info=discover(x,y,folds,model=model,states=2,length=4,epochs=1,allow_fit=True)
    assert stats['opportunities']==len(events) and events.forecast_available.any()
    assert info[0]['formulas'] and info[0]['train_size']>=30
    assert events.pred_long_bp.notna().any()

def test_exposure():
    x,y,f=sample()
    y['side']=1
    w=single_position(y)
    assert w.side.iloc[0]==1 and w.side.iloc[1:7].sum()==0
    y.iloc[0,y.columns.get_loc('status')]='exit_missing'
    assert single_position(y).side.sum()==1
    assert windows(x.drop(x.index[5]),4)[3]==9

def test_future_unchanged():
    x,y,f=sample()
    e,_,_=discover(x,y,f,states=2,allow_fit=True)
    y.loc[e.index,'long_bp']=99999
    x.loc[e.index[8]:,'m5_momentum']+=1
    z,_,_=discover(x,y,f,states=2,allow_fit=True)
    pd.testing.assert_frame_equal(e.pred_long_bp.iloc[:8].to_frame(),z.pred_long_bp.iloc[:8].to_frame())


