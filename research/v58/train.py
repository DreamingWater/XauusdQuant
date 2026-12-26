import torch as t
from torch import nn
import numpy as np,pandas as pd,sys
from pathlib import Path
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R.parent/'factor_deep3'))
from guard import guard
guard()
print(t.cuda.get_device_name())
g=pd.read_csv(R/'labels.csv');d=np.load(R/'data.npz')
assert (pd.to_datetime(g.utc,utc=True).astype('int64').values==d['T']).all() or np.array_equal(pd.to_datetime(g.utc,utc=True),pd.to_datetime(d['T'],utc=True))
def feat(w):
 o,h,l,c=w.transpose(2,0,1)
 return t.tensor((np.stack([c-o,h-o,l-o,o-np.roll(c,1,axis=1)],2)/o[:,:,None])[:,1:]*1e4,device='cuda',dtype=t.float32).clamp(-100,100)
A=feat(d['A']).reshape(-1,4);B=feat(d['B']).reshape(-1,4)
I=t.arange(150,device='cuda')*48+47;J=t.arange(150,device='cuda')*32+31
src=(R.parent/'v57/train.py').read_text(encoding='utf-8-sig')
exec(src[src.index('class Model'):src.index('def score')])
keys='udr?'
y=np.array([keys.index(q) for q in g.L]);Y=t.tensor(y,dtype=t.long,device='cuda')
x=t.arange(150,device='cuda')
def indices(m):return x[t.tensor(m,device='cuda')]
tr=indices((g.month.values==4)&(y<3));va=indices((g.month.values==5)&(y<3));test=(g.month.values==6)&(y<3)
def score(a,b):
 c=np.bincount(a*4+b,minlength=16).reshape(4,4)
 return (2*c.diagonal()/np.maximum(c.sum(0)+c.sum(1),1))[:3]
rows=[]
def record(name,p):
 g[name]=[keys[q] for q in p]
 f=score(y[test],p[test]);rows.append([name,(p[test]==y[test]).sum(),f.mean(),*f])
w=d['A'][:,-12:];p=np.column_stack([w[:,0,0],w[:,:,3]])
delta=p[:,-1]-p[:,0];z=delta/np.maximum(np.linalg.norm(np.diff(p),axis=1),1e-9);r=abs(delta)/np.maximum(np.ptp(p,axis=1),1e-9)
record('rule',np.select([(z>=1.15)&(r>=.65),(z<=-1.15)&(r>=.65),(abs(z)<=.65)&(r<=.45)], [0,1,2],3))
record('simple',np.select([(delta>0)&(r>=.55),(delta<0)&(r>=.55)],[0,1],2))
for name,n,k in [('A',12,0),('H',48,32)]:
 for warm in [False,True]:
  tag=name+('tune' if warm else 'new');out=[]
  for seed in [58,59,60]:
   t.manual_seed(seed);model=Model(n,k,name=='H').cuda()
   if warm:
    model.load_state_dict(t.load(R.parent/'v57'/(name+'.pt'),weights_only=True))
    if seed==58:
     with t.no_grad():record(name+'old',model.eval()(x)[0].argmax(1).cpu().numpy())
   opt=t.optim.AdamW(model.parameters(),lr=.0003 if warm else .002)
   weight=t.bincount(Y[tr]).float().rsqrt()
   best=-1
   for ep in range(80):
    model.train();opt.zero_grad();loss=nn.functional.cross_entropy(model(tr)[0][:,:3],Y[tr],weight=weight)
    loss.backward();t.nn.utils.clip_grad_norm_(model.parameters(),1);opt.step()
    with t.no_grad():
     v=model.eval()(va)[0][:,:3].argmax(1)
     s=score(Y[va].cpu().numpy(),v.cpu().numpy()).mean()
     if s>best:
      best=s;stop=ep;t.save(model.state_dict(),R/f'{tag}{seed}.pt')
     if ep-stop>=20:break
   model.load_state_dict(t.load(R/f'{tag}{seed}.pt',weights_only=True))
   with t.no_grad():prob=model.eval()(x)[0][:,:3].softmax(1).cpu().numpy()
   out.append(prob);record(tag+str(seed),prob.argmax(1))
  record(tag,np.mean(out,axis=0).argmax(1))
g[g.month==6].to_csv(R/'june.csv',index=False)
m=pd.DataFrame(rows,columns='model correct macro up down range'.split());print(m.round(3).to_string(index=False));m.to_csv(R/'scores.csv',index=False)
guard()
