import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'v60'))
from train import *
U=R.parent/'v61';guard();z=np.load(U/'work.npz')
class Old(nn.Module):
 def __init__(self):
  super().__init__();self.proj=nn.Linear(4,32);self.pos=nn.Parameter(t.zeros(1,44,32));self.blocks=nn.Sequential(*[nn.TransformerEncoderLayer(32,4,64,.1,'gelu',batch_first=True) for _ in range(2)]);self.out=nn.Linear(32,3)
 def forward(self,x):return self.out(self.blocks(self.proj(x[:,:,:4])+self.pos[:,:x.size(1)]).mean(1))
out={}
with t.no_grad():
 X=feat(z['short'])
 for seed in (58,59,60):
  for k,x in [('L',X),('B',feat(np.load(U/'m15.npy')[:,-13:]))]:
   if k=='B':
    o,h,l,c=np.load(U/'m15.npy').transpose(2,0,1)
    x=t.tensor((np.stack([c-o,h-o,l-o,o-np.roll(c,1,axis=1)],2)/o[:,:,None])[:,1:]*1e4,device='cuda',dtype=t.float32).clamp(-100,100)
    x=x/x[:,:,0].square().mean(1).sqrt().clamp_min(.25)[:,None,None]
   m=Old().cuda();tag=k+str(seed);m.load_state_dict(t.load(R.parent/'v59'/(tag+'.pt'),weights_only=True));out['old'+tag]=m.eval()(x).softmax(1).cpu().numpy()
  for k in ['A','Aplus','B','C','C4','D']:
   tag=k+str(seed);m=Model(k).cuda();m.load_state_dict(t.load(R/(tag+'.pt'),weights_only=True));out[tag]=m.eval().enc(X).cpu().numpy()
np.savez(U/'emb.npz',**out);guard()
