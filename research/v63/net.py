import sys,os,time,copy
from pathlib import Path
R=Path(__file__).resolve().parent
sys.path.insert(0,str(R.parent/'v60'))
from train import t,nn,F,guard,np
z=np.load(R/'data.npz');D=z['D'];ix=z['idx'];yr=z['year'];wins=[1,5,10,20]
def targets():
 labels=[];old=[];eff=[]
 for n in wins:
  x=D[ix[:,-n:]].reshape(len(ix),-1,4);c=x[:,:,3];valid=np.isfinite(c);r=np.nanmax(x[:,:,1],1)-np.nanmin(x[:,:,2],1)
  a=x[np.arange(len(ix)),valid.argmax(1),0];net=(c[:,-1]-a)/r
  u=valid.cumsum(1)/valid.sum(1)[:,None];early=np.nanmean(np.where(u<=.25,c,np.nan),1);late=np.nanmean(np.where(u>.75,c,np.nan),1)
  slope=(late-early)/r
  y=.35*net+.65*slope
  labels.append(np.where(y>.32,0,np.where(y<-.32,2,1)))
  old.append(np.where(net>.45,0,np.where(net<-.45,2,1)))
  eff.append(abs(net)/(np.nansum(abs(np.diff(c)),1)/r+1e-6))
 return np.array(labels).T,np.array(old).T,np.array(eff).T
Y,O,E=targets()
smooth=E>np.median(E[yr<2024],0)
mask=np.isfinite(D[:,:,0]);a=D[np.arange(len(D)),mask.argmax(1),0]
last=D[np.arange(len(D)),22-mask[:,::-1].argmax(1),3]
gap=np.r_[0,np.diff(np.log(last))]*1000
raw=np.arcsinh(1000*np.log(D/a[:,None,None]))
# net return relative to first valid open, no previous-day input for 1d
day=np.stack([np.arcsinh(1000*np.log(u/a)) for u in [np.nanmax(D[:,:,1],1),np.nanmin(D[:,:,2],1),last]],1)
def gpu(x):return t.as_tensor(x,device='cuda')
X=gpu(np.nan_to_num(raw).astype('f'));M=gpu(mask);I=gpu(ix);A=gpu(day.astype('f'));Z=gpu(Y.astype('int64'));S=gpu(smooth.astype('int64'))
def block(k):
 return nn.Sequential(*[nn.TransformerEncoderLayer(64,4,128,.1,'gelu',batch_first=True,norm_first=True) for _ in range(k)])
class Model(nn.Module):
 def __init__(self,k):
  super().__init__();self.k=k
  self.proj=nn.Linear(4,64);self.hour=nn.Parameter(t.randn(1,23,64)*.1);self.pos=nn.Parameter(t.randn(1,20,64)*.1)
  if k:self.inner=block(2)
  self.day=nn.Linear(67,64);self.outer=block(k or 2)
  self.single=nn.Sequential(nn.LayerNorm(64),nn.Linear(64,5))
  self.fuse=nn.Sequential(nn.LayerNorm(256),nn.Linear(256,128),nn.GELU(),nn.Dropout(.1),nn.Linear(128,12))
 def forward(self,b):
  ids,j=t.unique(I[b],return_inverse=True);m=M[ids];u=self.proj(X[ids])+self.hour
  if self.k:
   for layer in self.inner:u=layer(u,src_key_padding_mask=~m)
  u=(u*m[:,:,None]).sum(1)/m.sum(1,keepdim=True)
  d=self.day(t.cat([u,A[ids]],1))[j]+self.pos
  # independent windows, same weights
  v=t.stack([self.outer(d[:,-n:]).mean(1) for n in wins],1)
  q=self.single(v)
  return q[:,:,:3],q[:,:,3:],self.fuse(v.flatten(1)).view(-1,4,3)
def f(y,p):
 cm=np.bincount((y*3+p).flatten(),minlength=9).reshape(3,3);return (2*cm.diagonal()/np.maximum(1,cm.sum(0)+cm.sum(1))).mean()
@t.no_grad()
def infer(m,b):
 m.eval();return np.concatenate([t.stack([p,r],1).softmax(-1).cpu().numpy() for h in b.split(128) for p,_,r in [m(h)]])
if __name__=='__main__':
 guard();print(t.cuda.get_device_name())
 tr=gpu(np.where(yr<2024)[0]);va=gpu(np.where(yr==2024)[0]);te=gpu(np.where(yr==2025)[0])
 np.savez(R/'rules.npz',y=Y,old=O,smooth=smooth)
 for seed in [58,59,60]:
  for k in [0,2,4,6]:
   tag=f'm{k}_{seed}';path=R/(tag+'.npz')
   if path.exists():continue
   guard();t.manual_seed(seed);start=time.time();m=Model(k).cuda();opt=t.optim.AdamW(m.parameters(),lr=.0008);sch=t.optim.lr_scheduler.CosineAnnealingLR(opt,16,eta_min=.00008);best=-1;log=[]
   t.manual_seed(seed+100)
   for ep in range(16):
    m.train();perm=tr[t.randperm(len(tr),generator=t.Generator().manual_seed(seed*100+ep))]
    for b in perm.split(128):
     p,s,r=m(b);ce=lambda x,y:F.cross_entropy(x.flatten(0,1),y.flatten())
     loss=ce(p,Z[b])+ce(r,Z[b])+.15*ce(s,S[b]);opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(m.parameters(),1);opt.step()
    sch.step();q=infer(m,va).argmax(-1);v=np.mean([f(Y[yr==2024,j],q[:,l,j]) for j in range(4) for l in range(2)]);log.append(v)
    if v>best:best=v;state=copy.deepcopy(m.state_dict())
   m.load_state_dict(state);p=infer(m,te);assert np.isfinite(p).all()
   t.save(state,R/(tag+'.pt'));np.savez(path,p=p,log=log,sec=time.time()-start,count=sum(x.numel() for x in m.parameters()))
   print(tag,best,round(time.time()-start,1),flush=True)
 guard()
