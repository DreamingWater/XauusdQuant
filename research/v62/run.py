from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'v60'))
from train import *
U=R.parent/'v62';V=R.parent/'v61'
guard()
class H(nn.Module):
 def __init__(self,n,f):
  super().__init__();self.fc=nn.Linear(f,32);self.pos=nn.Parameter(t.randn(1,n,32)*.1);self.enc=nn.Sequential(*[nn.TransformerEncoderLayer(32,4,96,.1,'gelu',batch_first=True,norm_first=True) for _ in range(2)])
  self.head=nn.Sequential(nn.LayerNorm(32),nn.Linear(32,3))
 def forward(self,x):return self.head(self.enc(self.fc(x)+self.pos)[:,-1])
def norm(x):
 return (x-x[:,0:1,0:1])/(x[:,:,1].max(1)-x[:,:,2].min(1))[:,None,None]
def gpu(x):return t.tensor(x,device='cuda',dtype=t.float32)
@t.no_grad()
def infer(m,x):
 m.eval();return t.cat([m(q) for q in x.split(256)]).softmax(1).cpu().numpy()
v=np.load(V/'work.npz');te=v['year']==2025;X=gpu(norm(v['x'][te]));ps=[]
for seed in [58,59,60]:
 m=H(46,4).cuda();m.load_state_dict(t.load(V/f'H{seed}.pt',weights_only=True));ps.append(infer(m,X))
pred=np.mean(ps,0);print('reload',abs(pred-np.load(V/'long.npy')).max());assert np.array_equal(pred.argmax(1),np.load(V/'long.npy').argmax(1))
z=np.load(U/'data.npz');yr=z['yr'];a=z['a'];tr=t.tensor(np.where(yr<2024)[0],device='cuda');va=yr==2024
out={'old':pred[np.searchsorted(v['idx'][te],z['ix'][a])]}
for name,n in [('day',1),('two',10),('month',20),('daily',20)]:
 x=z['X'][:,-n:];b=norm(x.reshape(len(x),-1,4));y=np.where(b[:,-1,3]>.45,0,np.where(b[:,-1,3]<-.45,2,1))
 if name=='daily':
  b=b.reshape(len(x),n,23,4);b=np.stack([b[:,:,0,0],b[:,:,:,1].max(2),b[:,:,:,2].min(2),b[:,:,-1,3]],2)
 elif n>1:b=b.reshape(len(x),n,92)
 X=gpu(b);Y=t.tensor(y,device='cuda',dtype=t.long);ps=[]
 for seed in [58,59,60]:
  t.manual_seed(seed);m=H(*b.shape[1:]).cuda();opt=t.optim.AdamW(m.parameters(),lr=.001);best=-1
  for ep in range(30):
   m.train()
   for i in tr[t.randperm(len(tr),device='cuda')].split(128):
    opt.zero_grad();loss=F.cross_entropy(m(X[i]),Y[i]);loss.backward();opt.step()
   p=infer(m,X[va]).argmax(1);f=score(y[va,None],p[:,None])[0]
   if f>best:best=f;state=copy.deepcopy(m.state_dict())
  m.load_state_dict(state);t.save(state,U/f'{name}{seed}.pt');ps.append(infer(m,X))
 out[name]=np.mean(ps,0);out[name+'rule']=y;print(name);guard()
np.savez(U/'result.npz',**out)

