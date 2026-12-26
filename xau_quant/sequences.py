"""Neural regression on contiguous historical windows only."""
import numpy as np
import pandas as pd
from .models import SequenceNet
from .data import require,development
from .opportunities import STEP

def windows(x,length):
    development(x.index)
    require(2<=length<=256 and x.index.is_unique,'Window size')
    ends=np.arange(length-1,len(x))
    ok=(x.index[ends]-x.index[ends-length+1]==(length-1)*STEP)
    require(((x.index-x.index[0])%STEP==pd.Timedelta(0)).all(),'Grid')
    return ends[ok]

def predict_sequence(x,y,train,valid,kind,length=12,epochs=2,*,allow_fit=False):
    if not allow_fit:raise PermissionError('Disabled')
    import torch
    from sklearn.preprocessing import StandardScaler
    require(x.index.equals(y.index) and not (train&valid).any(),'Sample alignment')
    end=windows(x,length)
    tr=end[np.asarray(train)[end]]
    va=end[np.asarray(valid)[end]]
    require(len(tr)>0 and len(va)>0 and tr.max()<va.min() and epochs>=1,'Sequence split')
    z=StandardScaler().fit(x.iloc[tr]).transform(x)
    data=torch.tensor(z,dtype=torch.float32)
    target=torch.tensor(y.values,dtype=torch.float32)
    torch.manual_seed(17)
    net=SequenceNet.build(x.shape[1],kind)
    opt=torch.optim.AdamW(net.parameters(),lr=.001)
    offset=torch.arange(1-length,1)
    def batches(ids):
        for start in range(0,len(ids),64):
            idx=torch.as_tensor(ids[start:start+64],dtype=torch.long)
            yield idx,data[idx[:,None]+offset]
    for _ in range(epochs):
        net.train()
        for idx,seq in batches(tr):
            opt.zero_grad()
            loss=torch.nn.functional.smooth_l1_loss(net(seq),target[idx])
            require(torch.isfinite(loss).item(),'Loss')
            loss.backward()
            opt.step()
    net.eval()
    with torch.no_grad():
        pred=torch.cat([net(seq) for _,seq in batches(va)]).numpy()
    return x.index[va],pred

