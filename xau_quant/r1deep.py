"""Incremental sequence learning, only new eligible labels each month."""
import torch,numpy as np,pandas as pd,time,psutil
from .models import SequenceNet
from .r1fit import P,read_inputs,ms,cutoff
from .sequences import windows

def run():
    torch.set_num_threads(3)
    torch.manual_seed(17)
    torch.use_deterministic_algorithms(True)
    timer=time.time()
    import pyarrow.parquet as pq
    pieces=[]
    for m in pd.period_range('2016-01','2025-12',freq='M'):
        z=pd.read_parquet(P/'inputs'/f'{m}.parquet')
        pieces.append(z.loc[(z.main_status!=4)&z.iloc[:,:68].notna().all(axis=1),z.columns[:73]])
    df=pd.concat(pieces)
    del pieces
    assert df.index.is_unique and df.index.is_monotonic_increasing and df.index.max()<cutoff(2026)
    
    x=df.iloc[:,:68]
    warm=df.index<cutoff(2021)
    center=x.loc[warm].mean()
    scale=x.loc[warm].std().clip(lower=1e-6)
    v=torch.from_numpy(np.ascontiguousarray(((x-center)/scale).clip(-8,8).values,dtype='float32'))
    y=torch.tensor(df[['main_buy','main_sell']].values,dtype=torch.float32)
    ids=windows(x,12)
    labels=df[[l for l in df if l.startswith("main_")]]
    names=list(x.columns)
    del x,df
    df=labels
    saved={}
    for model in ['lstm','transformer']:
        net=SequenceNet.build(68,model,16)
        opt=torch.optim.AdamW(net.parameters(),lr=.002)
        saved[model]=(net,opt)
    trained=np.zeros(len(df),bool)
    offset=torch.arange(-11,1)
    for p in pd.period_range('2021-01','2026-01',freq='M'):
        a=p.start_time.tz_localize('UTC')
        b=a+pd.offsets.MonthBegin()
        mask=(df.index<a)&(df.main_status.values==0)&(df.main_exit.values<ms(a))&~trained
        tr=ids[mask[ids]]
        assert (df.main_exit.values[tr]<ms(a)).all()
        trained[tr]=True
        val=ids[((df.index>=a)&(df.index<b))[ids]]
        out=pd.DataFrame(index=df.index[val])
        for name,(net,opt) in saved.items():
            net.train()
            for _ in range(2):
                order=torch.tensor(tr)[torch.randperm(len(tr))]
                for k in order.split(512):
                    opt.zero_grad()
                    pred=net(v[k[:,None]+offset])
                    loss=torch.nn.functional.smooth_l1_loss(pred,y[k])
                    assert torch.isfinite(loss)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
                    opt.step()
            net.eval()
            if len(val):
                with torch.no_grad():
                    pred=torch.cat([net(v[k[:,None]+offset]) for k in torch.tensor(val).split(512)]).numpy()
                    assert np.isfinite(pred).all()
                    out[name+'_L'],out[name+'_S']=pred.T
        if len(val):out.to_parquet(P/f'deep_{p}.parquet')
        print(p,len(tr),len(val),int(trained.sum()),round(time.time()-timer,1),flush=True)
    torch.save({**{name:net.state_dict() for name,(net,_) in saved.items()},'center':center.tolist(),'scale':scale.tolist(),'features':names},P/'networks_through_2025.pt')
if __name__=='__main__':run()


