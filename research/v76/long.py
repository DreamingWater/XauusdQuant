import torch as t,numpy as np,pandas as pd,types
from torch import nn
from pathlib import Path
O=Path(__file__).resolve().parent;P=O.parent;R=P/'v63'
t.set_num_threads(3);t.set_grad_enabled(False);t.backends.mha.set_fastpath_enabled(False)
src=(R/'net.py').read_text(encoding='utf-8-sig')
scope=globals().copy()
exec(src[src.index('z=np.load'):src.index("if __name__")].replace("device='cuda'","device='cpu'"),scope)
n=types.SimpleNamespace(**scope)
yr,ix,D,E,z=n.yr,n.ix,n.D,n.E,n.z
assert yr.max()==2025
gpu=n.gpu
rows=[]
def run(path,k,b):
 m=n.Model(k);m.load_state_dict(t.load(path.with_suffix('.pt'),map_location='cpu',weights_only=True))
 return m
for k in [0,2,4,6]:
 for seed in [58,59,60]:
  path=R/f'm{k}_{seed}'
  pp=n.infer(run(path,k,None),gpu(np.where(yr==2025)[0]))
  saved=np.load(path.with_suffix('.npz'))['p']
  rows.append([path.name,abs(pp-saved).max(),(pp.argmax(-1)!=saved.argmax(-1)).sum()])
 print(k,rows[-1])
R=P/'v64'
src=(R/'fit.py').read_text(encoding='utf-8-sig')
exec(src[src.index('s=np.load'):src.index('S=gpu')])
for mode in ['base','gap','aug','mirror','deep']:
 scope['X'],scope['A']=base if mode=='base' else alt
 for seed in [58,59,60]:
  path=R/f'{mode}{seed}';m=run(path,6 if mode=='deep' else 4,None)
  u=n.infer(m,T);scope['I']=n.I-5;bb=n.infer(m,T);scope['I']=n.I
  pp=np.stack([bb[:,0,3],u[:,0,1],bb[:,1,3],u[:,1,1]],1)
  saved=np.load(path.with_suffix('.npz'))['p']
  rows.append([path.name,abs(pp-saved).max(),(pp.argmax(-1)!=saved.argmax(-1)).sum()])
 print(mode,rows[-1])
pd.DataFrame(rows,columns=['model','maxError','changed']).to_csv(O/'weights.csv',index=False)
