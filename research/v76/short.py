from pathlib import Path
import torch as t,numpy as np,pandas as pd
from torch import nn
O=Path(__file__).resolve().parent;P=O.parent;R=P/'v59'
t.set_grad_enabled(False);t.set_num_threads(3)
src=(R/'train.py').read_text(encoding='utf-8-sig')
exec((src[src.index('def feat'):src.index('A=feat')]+src[src.index('class Net'):src.index('rows=[]')]).replace("device='cuda'","device='cpu'"))
z=np.load(R/'data.npz');g=pd.read_csv(R/'pred.csv',parse_dates=['time'])
def predict(a,b,ks):
 global A,B
 A=feat(a).reshape(-1,4);B=feat(b).reshape(-1,4)
 out={}
 for k in ks:
  prob=[]
  for seed in [58,59,60]:
   net=Net(k);net.load_state_dict(t.load(R/f'{k}{seed}.pt',map_location='cpu',weights_only=True));net.eval()
   p=np.concatenate([net(idx).softmax(1).numpy() for idx in t.arange(len(a)).split(512)])
   prob.append(p)
  out[k]=np.mean(prob,axis=0)
  if 'S' in ks:
   for name,v in zip(['58','59','60','new'],prob+[out[k]]):print(k,name,sum(v.argmax(1)!=g[k+name].values))
 return out
o=predict(z['A'],z['B'],'LBS');np.savez(O/'short.npz',**o)
c=pd.read_parquet(P/'v65/candidates.parquet');T=pd.DatetimeIndex(c.time[c.time.dt.year>=2024]);assert T.year.max()==2025
def bars(n,l):
 m=pd.read_parquet(P/f'bars_checked/train_2016_2025/M{n}.parquet')
 m=m[m.full_minutes&m.in_23h_window&~m.ambiguous_close&~m.ambiguous_open].set_index('available_utc')
 t=(T.asi8[:,None]-np.arange(l-1,-1,-1)*60000000000*n).flatten()
 v=m.reindex(pd.to_datetime(t,utc=True))
 return np.stack([(v['bid_'+k]+v['ask_'+k])/2 for k in ['open','high','low','close']],1).reshape(len(T),l,4)
a=bars(5,49);b=bars(15,33)
mask=np.isfinite(a+b[:,0:1]).all((1,2))&np.isfinite(b).all((1,2))
o=predict(a[mask],b[mask],'LB')
np.savez(O/'dense.npz',T=T.asi8[mask],**o);print(len(T),mask.sum())
