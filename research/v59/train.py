import torch as t
from torch import nn
from pathlib import Path
import pandas as pd,numpy as np,sys
from sklearn.metrics import f1_score,confusion_matrix
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R.parent/'factor_deep3'))
from guard import guard
guard();print(t.cuda.get_device_name())
d=np.load(R/'data.npz');g=pd.read_csv(R/'locked.csv');a,b=d['A'],d['B']
assert np.array_equal(pd.to_datetime(g.time,utc=True).asi8 if False else pd.DatetimeIndex(g.time).asi8,d['T'])
p=b[:,1:-4,3];r=(p[:,-1]-p[:,0])/np.maximum(np.ptp(p,axis=1),1e-6)
up=r>=.45;down=r<=-.45
revup=a[:,-1,3]>p[:,-8:].max(1);revdn=a[:,-1,3]<p[:,-8:].min(1)
def structure(l):
 return np.select([up&(l==2)&revdn,down&(l==0)&revup,up&(l==2),down&(l==0),(up&(l==0))|(down&(l==2))],[3,3,0,1,2],4)
for k in ['0','1','']:
 g['S'+k]=structure(g['L'+k])
g.S=g.S.where(g.S0==g.S1,-1)
print(pd.crosstab(g.year,g.S))
def feat(w):
 o,h,l,c=w.transpose(2,0,1)
 return t.tensor((np.stack([c-o,h-o,l-o,o-np.roll(c,1,axis=1)],2)/o[:,:,None])[:,1:]*1e4,device='cuda',dtype=t.float32).clamp(-100,100)
A=feat(a).reshape(-1,4);B=feat(b).reshape(-1,4);x=t.arange(len(g),device='cuda');I=x*48+47;J=x*32+31
src=(R.parent/'v57/train.py').read_text(encoding='utf-8-sig')
exec(src[src.index('class Model'):src.index('def score')])
class Net(nn.Module):
 def __init__(self,k):
  super().__init__();self.k=k
  self.proj=nn.Linear(4,32);self.pos=nn.Parameter(t.randn(1,44,32)*.12)
  self.blocks=nn.Sequential(*[nn.TransformerEncoderLayer(32,4,64,.1,'gelu',batch_first=True) for _ in range(2)])
  self.out=nn.Linear(96 if k=='S' else 32,5 if k=='S' else 3)
 def forward(self,h):
  def scale(q):return q/q[:,:,0].square().mean(1).sqrt().clamp_min(.25)[:,None,None]
  l=scale(A.reshape(-1,48,4)[h,-12:]);b=scale(B.reshape(-1,32,4)[h])
  q=l if self.k=='L' else b if self.k=='B' else t.cat([b,l],1)
  v=self.blocks(self.proj(q)+self.pos[:,:q.size(1)])
  u=v.mean(1) if self.k!='S' else t.cat([v[:,:28].mean(1),v[:,24:32].mean(1),v[:,32:].mean(1)],1)
  return self.out(u)
rows=[];test=g.year.values==2025
def report(k,name,pred):
 g[name]=pred
 for col in [k,k+'0',k+'1']:
  m=test&(g[col].values>=0);y=g[col].values[m];p=pred[m]
  f=f1_score(y,p,labels=list(range(5 if k=='S' else 3)),average=None,zero_division=0)
  rows.append([col,name,len(y),sum(y==p),np.mean(y==p),f.mean(),*f])
  if col==k and name==k+'new':print(k,confusion_matrix(y,p))
for k in 'LBS':
 guard();y=g[k].values;Y=t.tensor(y,device='cuda',dtype=t.long)
 train=x[t.tensor((g.year.values<2024)&(y>=0),device='cuda')];v=(g.year.values==2024)&(y>=0)
 val=x[t.tensor(v,device='cuda')];out=[]
 for seed in [58,59,60]:
  t.manual_seed(seed);net=Net(k).cuda();opt=t.optim.AdamW(net.parameters(),lr=.002)
  w=t.bincount(Y[train]).float().rsqrt();best=-1
  for ep in range(100):
   net.train()
   for h in train[t.randperm(len(train),device='cuda')].split(64):
    opt.zero_grad();loss=nn.functional.cross_entropy(net(h),Y[h],weight=w)
    loss.backward();t.nn.utils.clip_grad_norm_(net.parameters(),1);opt.step()
   with t.no_grad():
    pred=net.eval()(val).argmax(1).cpu().numpy()
    f=f1_score(y[v],pred,average='macro',zero_division=0)
    if f>best:best=f;stop=ep;t.save(net.state_dict(),R/f'{k}{seed}.pt')
    if ep-stop>=18:break
  net.load_state_dict(t.load(R/f'{k}{seed}.pt',weights_only=True))
  with t.no_grad():prob=net.eval()(x).softmax(1).cpu().numpy()
  report(k,k+str(seed),prob.argmax(1));out.append(prob)
  print(k,seed,stop,round(best,3))
 report(k,k+'new',np.mean(out,axis=0).argmax(1))
for name,paths in [('V57',[R.parent/'v57/A.pt']),('V58',list((R.parent/'v58').glob('Anew*.pt')))]:
 out=[]
 for path in paths:
  net=Model(12,0,False).cuda();net.load_state_dict(t.load(path,weights_only=True))
  with t.no_grad():out.append(net.eval()(x)[0][:,:3].softmax(1).cpu().numpy())
 assert len(out)==(1 if name=='V57' else 3)
 report('L',name,np.array([0,2,1])[np.mean(out,axis=0).argmax(1)])
for k,w in [('L',a[:,-12:]),('B',b[:,1:])]:
 z=np.column_stack([w[:,0,0],w[:,:,3]]);ratio=(z[:,-1]-z[:,0])/np.ptp(z,axis=1)
 report(k,k+'rule',np.select([ratio>=.55,ratio<=-.55],[0,2],1))
report('S','cascade',structure(g.Lnew))
g['prior']=r;g.to_csv(R/'pred.csv',index=False)
m=pd.DataFrame(rows,columns='target model N correct acc macro f0 f1 f2 f3 f4'.split());m.to_csv(R/'scores.csv',index=False)
print(m[m.target.str.len()==1].round(3).to_string(index=False));guard()
