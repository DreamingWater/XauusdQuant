import sys
from pathlib import Path
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R.parent/'v60'))
from train import *
R=Path(__file__).resolve().parent
guard()
z=np.load(R/'work.npz');x=z['x'];y=z['y'];yr=z['year']
a=x[:,0:1,0];r=(x[:,:,1].max(1)-x[:,:,2].min(1))[:,None,None]
X=t.tensor((x-a[:,:,None])/r,device='cuda',dtype=t.float32);Y=t.tensor(y,device='cuda')
tr=t.tensor(np.where(yr<2024)[0],device='cuda');va=yr==2024;te=yr==2025
class H(nn.Module):
 def __init__(self):
  super().__init__();self.fc=nn.Linear(4,32);self.pos=nn.Parameter(t.randn(1,46,32)*.1);self.enc=nn.Sequential(*[nn.TransformerEncoderLayer(32,4,96,.1,'gelu',batch_first=True,norm_first=True) for _ in range(2)])
  self.head=nn.Sequential(nn.LayerNorm(32),nn.Linear(32,3))
 def forward(self,x):return self.head(self.enc(self.fc(x)+self.pos)[:,-1])
ps=[]
for seed in [58,59,60]:
 t.manual_seed(seed);m=H().cuda();opt=t.optim.AdamW(m.parameters(),lr=.001);best=-1
 for ep in range(6):
  m.train()
  for h in tr[t.randperm(len(tr),device='cuda')].split(512):
   loss=F.cross_entropy(m(X[h]),Y[h]);opt.zero_grad();loss.backward();opt.step()
  m.eval()
  with t.no_grad():
   v=t.cat([m(q) for q in X[va].split(512)]).argmax(1).cpu().numpy()
   f=score(y[va,None],v[:,None])[0]
   if f>best:best=f;state=copy.deepcopy(m.state_dict())
 m.load_state_dict(state);t.save(state,R/f'H{seed}.pt')
 with t.no_grad():ps.append(t.cat([m(q) for q in X[te].split(512)]).softmax(1).cpu().numpy())
 print(seed,best);guard()
np.save(R/'long.npy',np.mean(ps,0))
