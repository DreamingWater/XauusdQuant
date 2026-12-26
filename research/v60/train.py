import os
os.environ['CUDA_CACHE_DISABLE']='1'
import torch as t
from torch import nn
import torch.nn.functional as F
import numpy as np,time,copy,sys
from pathlib import Path
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R.parent/'factor_deep3'))
from guard import guard
dev='cuda';t.set_float32_matmul_precision('high')
def feat(w):
 o,h,l,c=t.tensor(w,device=dev,dtype=t.float64).unbind(-1)
 gap=o[:,1:]-c[:,:-1];o,h,l,c=[q[:,1:] for q in [o,h,l,c]]
 factor=1e4/o
 raw=t.stack([(c-o)*factor,(h-o)*factor,(l-o)*factor,gap*factor],2).float().clamp(-100,100)
 norm=raw[:,:,0].square().mean(1,keepdim=True).sqrt().clamp_min(.25)
 base=raw/norm[:,:,None]
 path=((c-o[:,:1])*1e4/o[:,:1]).float()
 d=t.diff(path,dim=1,prepend=t.zeros_like(path[:,:1]))
 extra=t.stack([path/norm,d/norm,t.diff(d,dim=1,prepend=t.zeros_like(d[:,:1]))/norm,t.asinh(d/4),t.log1p(((h-l)*factor).float()),norm.log().expand_as(d),t.asinh(path/12),t.arange(12,device=dev).expand_as(d)/6-1],2)
 return t.cat([base,extra.clamp(-10,10)],2)
class Res(nn.Module):
 def __init__(self,dil):
  super().__init__();self.c=nn.Conv1d(64,64,3,padding=dil,dilation=dil);self.n=nn.LayerNorm(64)
 def forward(self,x):return x+F.gelu(self.c(self.n(x).transpose(1,2)).transpose(1,2))
class Encoder(nn.Module):
 def __init__(self,k):
  super().__init__();self.small=k in ['A','Aplus'];self.orig=k=='A'
  d=32 if self.small else 64;self.d=d
  self.proj=nn.Linear(4 if self.orig else 12,d)
  self.pos=nn.Parameter(t.randn(1,12,d)*.12)
  self.cnn=nn.Identity() if self.small else nn.Sequential(*[Res(i) for i in ([1,2,4,1] if k=='B' else [1,2])])
  self.layers=nn.Identity() if k=='B' else nn.Sequential(*[nn.TransformerEncoderLayer(d,4,64 if self.small else 192,.1,'gelu',batch_first=True,norm_first=not self.small) for _ in range(4 if k=='C4' else 2)])
  if not self.small:self.norm=nn.LayerNorm(d);self.gate=nn.Linear(d,1)
 def forward(self,x,seq=False):
  u=self.layers(self.cnn(self.proj(x[:,:,:4] if self.orig else x)+self.pos))
  if self.small:return u.mean(1)
  u=self.norm(u)
  return u if seq else (u*self.gate(u).softmax(1)).sum(1)
class Model(nn.Module):
 def __init__(self,k):
  super().__init__();self.enc=Encoder(k);self.head=nn.Linear(self.enc.d,9)
 def forward(self,x):return self.head(self.enc(x)).view(-1,3,3)
def score(y,p):
 out=[]
 for a,b in zip(y.T,p.T):
  c=np.bincount(a*3+b,minlength=9).reshape(3,3);out.append((2*c.diagonal()/np.maximum(1,c.sum(0)+c.sum(1))).mean())
 return np.array(out)
def jepa(net,X,tr):
 enc=net.enc;teacher=copy.deepcopy(enc).eval().requires_grad_(False)
 predictor=nn.Sequential(nn.Linear(64,128),nn.GELU(),nn.Linear(128,64)).cuda()
 opt=t.optim.AdamW([*enc.parameters(),*predictor.parameters()],lr=.0007)
 for ep in range(12):
  for h in tr[t.randperm(len(tr),device=dev)].split(512):
   x=X[h];offset=t.randint(0,9,(len(h),1),device=dev)
   mask=(t.arange(12,device=dev)-offset);mask=((mask>=0)&(mask<4)).unsqueeze(-1)
   # hide block before convolutions
   z=predictor(enc(x.masked_fill(mask,0),True))
   with t.no_grad():target=teacher(x,True)
   loss=((z-target).square()*mask).mean()*3
   opt.zero_grad(set_to_none=True);loss.backward();opt.step()
   with t.no_grad():t._foreach_lerp_(list(teacher.parameters()),list(enc.parameters()),.01)
  print('pre',ep,round(loss.item(),4),round(target.std((0,1)).mean().item(),4),flush=True)
def main():
 guard();print(t.cuda.get_device_name());data=np.load(R/'batch.npz');X=feat(data['w']);Y=t.tensor(data['l'],device=dev,dtype=t.long)
 y=data['y'];tr=t.tensor(np.where(y<2024)[0],device=dev);va=y==2024;te=y==2025
 for seed in (58,59,60):
  for k in ['A','Aplus','B','C','C4','D']:
   tag=k+str(seed);dest=R/(tag+'.npz')
   if dest.exists():continue
   guard();start=time.time();t.manual_seed(seed);net=Model(k).cuda()
   if k=='D':jepa(net,X,tr)
   t.manual_seed(seed+123)
   opt=t.optim.AdamW(net.parameters(),lr=.001)
   sched=t.optim.lr_scheduler.CosineAnnealingLR(opt,14,eta_min=.0001)
   best=-1;log=[]
   @t.no_grad()
   def infer(x):return t.cat([net(h) for h in x.split(512)]).softmax(-1).cpu().numpy()
   for ep in range(14):
    net.train()
    for h in tr[t.randperm(len(tr),device=dev)].split(512):
     opt.zero_grad(set_to_none=True)
     loss=F.cross_entropy(net(X[h]).flatten(0,1),Y[h].flatten())
     loss.backward();nn.utils.clip_grad_norm_(net.parameters(),1);opt.step()
    sched.step();net.eval();f=score(data['l'][va],infer(X[va]).argmax(2));log.append([ep,loss.item(),*f])
    if f.mean()>best:best=f.mean();stop=ep;state=copy.deepcopy(net.state_dict())
   net.load_state_dict(state);t.save(state,R/(tag+'.pt'));p=infer(X[te])
   with t.no_grad():emb=net.enc(feat(data['visual'])).cpu().numpy()
   assert np.isfinite(p).all()
   np.savez(dest,p=p,log=log,stop=stop,emb=emb,params=sum(q.numel() for q in net.parameters()),seconds=time.time()-start)
   print(tag,stop,round(best,4),score(data['l'][te],p.argmax(2)).round(4),round(time.time()-start,1),flush=True)
 guard()
if __name__=='__main__':main()
