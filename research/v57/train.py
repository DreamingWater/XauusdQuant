import os
os.environ['CUDA_CACHE_DISABLE']='1'
import torch as t
from torch import nn
import numpy as np,pandas as pd,time,sys
from pathlib import Path
R=Path(__file__).resolve().parent
sys.path.insert(0,str(R.parent/'factor_deep3'))
from guard import guard
guard()
assert t.cuda.is_available()
print(t.cuda.get_device_name())
def read(n):
 x=pd.read_parquet(R.parent/f'bars_checked/train_2016_2025/M{n}.parquet')
 assert x.index.is_unique and x.index.is_monotonic_increasing and x.index.year.max()==2025 and (x.available_utc==x.index+pd.Timedelta(minutes=n)).all()
 x=x[x.full_minutes & x.in_23h_window & ~x.ambiguous_close & ~x.ambiguous_open]
 x=x.set_index('available_utc')
 a=np.stack([(x['bid_'+k]+x['ask_'+k]).values/2 for k in ['open','high','low','close']],1)
 assert np.isfinite(a).all()
 return x.index,a
T,a=read(5);U,b=read(15)
i=np.arange(71,len(T));j=U.searchsorted(T[i],side='right')-1
m=(j>=31)&(T[i]-T[i-71]==pd.Timedelta(minutes=355))&(U[j]-U[j-31]==pd.Timedelta(minutes=465))&(T[i]-U[j]<pd.Timedelta(minutes=15))&(T[i].year==U[j-31].year)
i=i[m];j=j[m];D=T[i];assert (U[j]<=D).all()
def feat(a):
 o,h,l,c=a.T
 return t.tensor(np.stack([(c-o)/o,(h-o)/o,(l-o)/o,(o-np.roll(c,1))/o],1)*10000,device='cuda',dtype=t.float32).clamp(-100,100)
A=feat(a);B=feat(b)
# exact one-hour path proxy
w=a[i[:,None]+np.arange(-11,1)]
p=np.column_stack([w[:,0,0],w[:,:,3]])
d=p[:,-1]-p[:,0];z=d/np.maximum(1e-9,np.linalg.norm(np.diff(p),axis=1));r=abs(d)/np.maximum(np.ptp(p,axis=1),1e-9)
y=np.select([(z>=1.15)&(r>=.65),(z<=-1.15)&(r>=.65),(abs(z)<=.65)&(r<=.45)], [0,1,2],3)
tr=np.where(D.year<=2021)[0];va=np.where(D.year==2022)[0];te=np.where(D.year>=2023)[0]
print(len(tr),len(va),len(te),np.bincount(y[te]))
np.savez(R/'truth.npz',ts=D[te].asi8,y=y[te],w=w[te],year=D.year.values[te])
I,J,Y=[t.tensor(v,device='cuda',dtype=t.long) for v in (i,j,y)]
weights=t.tensor((len(tr)/np.bincount(y[tr]))**.5,device='cuda',dtype=t.float32)
class Model(nn.Module):
 def __init__(self,n,k,local):
  super().__init__();self.n=n;self.k=k;self.local=local
  self.lin=nn.Linear(4,32);self.pos=nn.Parameter(t.randn(1,n+k,32)*.15)
  self.net=nn.Sequential(*[nn.TransformerEncoderLayer(32,4,64,.08,'gelu',batch_first=True) for _ in range(2)])
  self.rec=nn.Linear(32,4);self.head=nn.Linear(32*(1+int(local)+int(k>0)),4)
 def forward(self,h,mask=False):
  n,k=self.n,self.k
  x=A[I[h,None]+t.arange(-n+1,1,device='cuda')]
  if k:x=t.cat([x,B[J[h,None]+t.arange(-k+1,1,device='cuda')]],1)
  if mask:
   q=t.rand(len(h),n,device='cuda')<.25
   if k:q=t.cat([q,t.ones(len(h),k,device='cuda',dtype=t.bool)],1)
   raw=x.masked_fill(q[:,:,None],0)
  else:raw=x
  scale=raw[:,:,0].square().mean(1).sqrt().clamp_min(.25)[:,None,None]
  v=self.net(self.lin(raw/scale)+self.pos)
  if mask:
   err=nn.functional.smooth_l1_loss(self.rec(v[:,:n]),x[:,:n]/scale,reduction='none')
   return (err.mean(2)*q[:,:n]).mean()
  f=[v[:,:n].mean(1)]
  if k:f.append(v[:,n:].mean(1))
  if self.local:f.append(v[:,n-12:n].mean(1))
  u=t.cat(f,1)
  return self.head(u),u
def score(y,p):
 c=np.bincount(y*4+p,minlength=16).reshape(4,4)
 return (2*c.diagonal()/(c.sum(0)+c.sum(1)))[:3].mean()
for name,n,k in zip('ABCDEFGH',[12,24,30,48,72,24,48,48],[0,0,0,0,0,16,32,32]):
 guard();start=time.time();t.manual_seed(57);rng=np.random.default_rng(57)
 model=Model(n,k,name=='H').cuda()
 opt=t.optim.AdamW(model.parameters(),lr=.002)
 @t.no_grad()
 def infer(idx,embed=False):
  model.eval()
  return t.cat([model(h)[int(embed)] for h in t.tensor(idx,device='cuda').split(1024)]).cpu().numpy()
 best=-1
 for ep in range(9):
  model.train()
  ids=rng.permutation(tr[ep%3::3])
  for h in t.tensor(ids,device='cuda').split(512):
   opt.zero_grad(set_to_none=True)
   loss=model(h,True) if ep<2 else nn.functional.cross_entropy(model(h)[0],Y[h],weight=weights)
   loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
  assert t.isfinite(loss)
  if ep==1:t.save(model.state_dict(),R/(name+'_pre.pt'))
  if ep>=2:
   f=score(y[va],infer(va).argmax(1))
   if f>best:
    best=f;t.save(model.state_dict(),R/(name+'.pt'))
  print(name,ep,round(float(loss.detach()),4),round(best,4),int(time.time()-start))
 model.load_state_dict(t.load(R/(name+'.pt'),weights_only=True))
 pred=infer(te).argmax(1)
 np.savez(R/(name+'.npz'),pred=pred,val=best)
 print('test',name,score(y[te],pred))
 model.load_state_dict(t.load(R/(name+'_pre.pt'),weights_only=True))
 np.savez(R/(name+'_emb.npz'),train=infer(tr[::12],True),test=infer(te[::3],True))
guard()
