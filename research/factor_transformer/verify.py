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
class Net(nn.Module):
    def __init__(self,dim):
        super().__init__()
        self.proj=nn.Linear(dim,32)
        self.pos=nn.Parameter(t.randn(1,8,32)*.02)
        self.layers=nn.Sequential(*[nn.TransformerEncoderLayer(32,4,64,.15,'gelu',batch_first=True,norm_first=True) for _ in range(2)])
        self.head=nn.Sequential(nn.LayerNorm(32),nn.Linear(32,3))
    def forward(self,x):
        return self.head(self.layers(self.proj(x)+self.pos)[:,-1])

p=pd.read_parquet(R/'predictions.parquet')
result=[]
for yr in [2020,2022,2024]:
    v=np.load(R/f'scaler_{yr}.npz')
    raw=np.nan_to_num((base-v['mean'])/v['std']).clip(-5,5)
    raw=pd.DataFrame(raw,columns=v['base'])
    def expr(n):
        if n.startswith('abs('):return raw[n[4:-1]].abs()
        if '*' in n:
            a,b=n.split('*');return raw[a]*raw[b]
        a,b=n.split('|');return raw[a]*np.tanh(abs(raw[b]))
    vals=np.stack([expr(n) for n in v['extra']],axis=1)
    vals=((vals-v['em'])/v['es']).clip(-5,5)
    test=(ts.year>=yr)&(ts.year<=yr+1)
    scores=pd.read_csv(R/f'factors_{yr}.csv',index_col=0)
    assert len(scores)==925
    for j,n in enumerate(v['extra']):
        train_ic=scores.loc[n,[str(u) for u in range(2016,yr-1)]].mean()
        test_ic=pd.Series(vals[ends[test],j]).corr(pd.Series(y[test,1]))
        result.append(dict(fold=yr,name=n,train=train_ic,test=test_ic,aligned=test_ic*np.sign(train_ic),same=int(train_ic*test_ic>0)))
    for name,x in [('Tbase',raw.values),('Tplus',np.column_stack([raw.values,vals]))]:
        net=Net(x.shape[-1])
        net.load_state_dict(t.load(R/f'{name}_{yr}.pt',map_location='cpu',weights_only=True))
        net.cuda().eval()
        with t.no_grad():
            mask=(ts.year>=yr-1)&(ts.year<=yr+1)
            a=t.cat([net(bat) for bat in t.tensor(x[ix[mask]],device='cuda').split(1024)]).cpu().numpy()*30
        b=p[(p.fold==yr)&(p.model==name)].loc[ts[mask],['h1','h2','h4']].values
        print(name,yr,len(a),abs(a-b).max())
        assert np.allclose(a,b,atol=.0002)
out=pd.DataFrame(result)
out.to_csv(R/'factor_forward.csv',index=False)
print(out.groupby('fold')[['same','aligned']].mean(),out.name.value_counts().head())
guard()
