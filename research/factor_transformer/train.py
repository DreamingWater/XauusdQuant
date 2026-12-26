from guard import *
import os
os.environ['OMP_NUM_THREADS']='4'
os.environ['MKL_NUM_THREADS']='4'
import torch as t,numpy as np,pandas as pd
from torch import nn
from sklearn.linear_model import Ridge
guard()
assert t.cuda.is_available()
print(t.__version__,t.cuda.get_device_name())
path=ROOT/'micro_study/opportunities.parquet'
assert sha(path)=='e55afcb6469924f2ed7e06076e099fe94bb5942d43cdc5aa6aebea2ff23d8bb2'
d=pd.read_parquet(path)
idx=d.index
assert idx.year.min()==2016 and idx.year.max()==2025 and idx.is_unique and idx.is_monotonic_increasing
cols='move Eret Jret Xret ti10 ti60 ti300 eff asym last peak'.split()
f=d[cols].copy()
for k in ['n10','n60','n300','age','gap']:f['log'+k]=np.log1p(d[k])
f['surge']=np.log((d.n60+1)*5/(d.n300+1))
f['recovery']=d.peak-d['last']
f['divergence']=d.Xret-d.move
f['accel']=d.ti10-d.ti300
f['abs_move']=d.move.abs()
f['hour_sin']=np.sin(idx.hour*np.pi/12)
f['hour_cos']=np.cos(idx.hour*np.pi/12)
f['weekday']=idx.dayofweek
f['missing']=f.isna().sum(axis=1)
f.replace([np.inf,-np.inf],np.nan,inplace=True)
base=f.to_numpy(dtype=np.float32)
ends=np.where((idx.to_series().diff(7)==pd.Timedelta(minutes=105)).values & (idx.hour<16))[0]
ix=ends[:,None]+np.arange(-7,1)
ts=idx[ends]
horizons=[3600,7200,14400]
target=np.stack([((d['b'+str(h)]+d['a'+str(h)])/(d.b0+d.a0)-1)*10000 for h in horizons],axis=1)
y=target[ends]
def mine(tr,year):
    train=ends[tr]
    def scale(v):
        mean=np.nanmean(v[train],axis=0)
        std=np.nanstd(v[train],axis=0).clip(1e-6)
        return np.nan_to_num((v-mean)/std).clip(-5,5),mean,std
    raw,mu,sd=scale(base)
    names=f.columns.tolist()
    def expressions():
        for i,n in enumerate(names):
            a=raw[:,i]
            yield 'abs('+n+')',abs(a)
            for j in range(i):
                b=raw[:,j]
                yield n+'*'+names[j],a*b
                yield n+'|'+names[j],a*np.tanh(abs(b))
                yield names[j]+'|'+n,b*np.tanh(abs(a))
    def ic(x,b):
        x=x-x.mean(axis=0)
        b=b-b.mean()
        return (b@x)/(np.linalg.norm(x,axis=0)*np.linalg.norm(b)+1e-8)
    keys=[];vals=[];stats=[]
    yrs=sorted(set(ts.year[tr]))
    masks=[ends[tr&(ts.year==yr)] for yr in yrs]
    def flush():
        mat=np.stack(vals,axis=1)
        stats.append(np.stack([ic(mat[m],np.clip(target[m,1],-80,80).astype('f')) for m in masks],axis=1))
        vals.clear()
    for name,v in expressions():
        keys.append(name);vals.append(v)
        if len(vals)==48:flush()
    if vals:flush()
    ics=np.vstack(stats)
    score=np.abs(ics.mean(1))-.45*ics.std(1)
    ranking=np.argsort(-score)
    candidates=set(ranking[:150])
    buf={j:v for j,(_,v) in enumerate(expressions()) if j in candidates}
    selected=[];prev=[]
    for j in ranking[:150]:
        v=buf[j][train];v=v-v.mean();v=v/(np.linalg.norm(v)+1e-8)
        if any(abs(v@p)>.75 for p in prev):continue
        selected.append(j);prev.append(v)
        if len(prev)==20:break
    assert len(selected)==20
    extra,em,es=scale(np.stack([buf[j] for j in selected],axis=1))
    out=pd.DataFrame(ics,columns=yrs,index=keys)
    out['score']=score;out['order']=-1
    out.loc[[keys[j] for j in selected],'order']=np.arange(20)
    out.sort_values('score',ascending=False).to_csv(R/f'factors_{year}.csv')
    np.savez(R/f'scaler_{year}.npz',mean=mu,std=sd,base=names,extra=[keys[j] for j in selected],em=em,es=es)
    return raw,np.column_stack([raw,extra])
class Net(nn.Module):
    def __init__(self,dim):
        super().__init__()
        self.proj=nn.Linear(dim,32)
        self.pos=nn.Parameter(t.randn(1,8,32)*.02)
        self.layers=nn.Sequential(*[nn.TransformerEncoderLayer(32,4,64,.15,'gelu',batch_first=True,norm_first=True) for _ in range(2)])
        self.head=nn.Sequential(nn.LayerNorm(32),nn.Linear(32,3))
    def forward(self,x):
        return self.head(self.layers(self.proj(x)+self.pos)[:,-1])
logs=[]
def fit(seq,name,year,tr,pred):
    t.manual_seed(876)
    net=Net(seq.shape[-1]).cuda()
    opt=t.optim.AdamW(net.parameters(),lr=.001,weight_decay=.02)
    xx=t.tensor(seq[tr],device='cuda')
    yy=t.tensor(y[tr],device='cuda',dtype=t.float32)/30
    for ep in range(6):
        net.train()
        losses=[]
        for ids in t.randperm(len(xx),device='cuda').split(512):
            opt.zero_grad(set_to_none=True)
            a=net(xx[ids])
            loss=nn.functional.smooth_l1_loss(a,yy[ids])
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step()
            losses.append(loss.detach())
        val=t.stack(losses).mean().item()
        assert np.isfinite(val)
        logs.append(dict(year=year,model=name,epoch=ep+1,loss=val))
    net.eval()
    with t.no_grad():
        out=t.cat([net(batch) for batch in t.tensor(seq[pred],device='cuda').split(1024)]).cpu().numpy()*30
    t.save(net.state_dict(),R/f'{name}_{year}.pt')
    print(name,year,len(xx),val,t.cuda.max_memory_allocated()//1048576,'MiB')
    return out
pieces=[]
for yr in [2020,2022,2024]:
    guard()
    tr=(ts.year<yr-1)&np.isfinite(y).all(axis=1)
    pred=(ts.year>=yr-1)&(ts.year<=yr+1)
    assert ts[tr].max()+pd.Timedelta(hours=5)<ts[pred].min()
    raw,ext=mine(tr,yr)
    print('mined',yr)
    for name,mat in [('base',raw),('plus',ext),('seq',ext),('Tbase',raw),('Tplus',ext)]:
        if name.startswith('T'):
            res=fit(mat[ix],name,yr,tr,pred)
        else:
            x=mat[ix].reshape(len(ix),-1) if name=='seq' else mat[ends]
            model=Ridge(alpha=.05*tr.sum()).fit(x[tr],np.clip(y[tr],-80,80))
            res=model.predict(x[pred])
            np.savez(R/f'{name}_{yr}.npz',coef=model.coef_,intercept=model.intercept_)
        assert np.isfinite(res).all()
        chunk=pd.DataFrame(res,index=ts[pred],columns=['h1','h2','h4'])
        chunk['model']=name;chunk['fold']=yr
        chunk['threshold']=np.quantile(np.abs(res[ts[pred].year==yr-1,1]),.9)
        pieces.append(chunk)
    pd.DataFrame(logs).to_csv(R/'loss.csv',index=False)
pd.concat(pieces).rename_axis('time').to_parquet(R/'predictions.parquet')
print('done',len(ends),len(cols),len(f.columns))
guard()
