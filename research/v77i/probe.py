from pathlib import Path
import sys,pandas as pd,numpy as np,torch as t
from torch import nn
O=Path(__file__).resolve().parent;P=O.parent
sys.path.insert(0,str(P/'v77g'))
from current_guard import guard
guard()
t.set_grad_enabled(False);t.set_num_threads(1)
R=P/'v59'
src=(R/'train.py').read_text(encoding='utf-8-sig')
exec((src[src.index('def feat'):src.index('A=feat')]+src[src.index('class Net'):src.index('rows=[]')]).replace("device='cuda'","device='cpu'"))
def bars(n):
 m=pd.read_parquet(P/f'bars_checked/train_2016_2025/M{n}.parquet')
 assert m.available_utc.dt.year.max()<=2025
 m=m[m.full_minutes&m.in_23h_window&~m.ambiguous_close&~m.ambiguous_open].set_index('available_utc')
 return pd.DataFrame({k:(m['bid_'+k]+m['ask_'+k])/2 for k in ['open','high','low','close']})
m=bars(5);b=bars(15)
def window(m,D,n,steps):
 time=D[:,None]//(n*60000)*(n*60000)+np.array(steps)*n*60000
 return m.reindex(pd.to_datetime(time.ravel(),unit='ms',utc=True)).values.reshape(len(D),-1,4)

q=pd.read_csv(P/'v77h/features.csv').query('year>=2024').set_index('uid')
D=q.decision.values
a=window(m,D,5,range(-48,1));b0=window(b,D,15,range(-32,1))
assert np.isfinite(a).all() and np.isfinite(b0).all()
aa=feat(a);bb=feat(b0)
nets=[]
for seed in (58,59,60):
 net=Net('S');net.load_state_dict(t.load(R/f'S{seed}.pt',map_location='cpu',weights_only=True));nets.append(net.eval())
def run(l,b):
 global A,B
 A=l.reshape(-1,4);B=b.reshape(-1,4)
 return np.mean([t.cat([net(j).softmax(1) for j in t.arange(len(q)).split(256)]).numpy() for net in nets],0)
print("prepared");p=run(aa,bb);print("initial")
out=pd.DataFrame(p,index=q.index,columns=['pullback','rally','continuation','reversal','other'])
out['score']=p[:,2]+p[:,3]
assert np.allclose(out.score,pd.read_csv(P/'v77h/scores.csv').set_index('uid').loc[q.index,'structureScore'],atol=2e-6)
rng=np.random.default_rng(771)
rec=[]
for name in ['order','interior','local','background','wick','mirror','flat']:
 for i in range(10 if name in ['order','interior'] else 1):
  x=aa.clone();y=bb.clone()
  for j,z in enumerate([x[:, -12:],y]):
   if name in ['order','interior']:
    v=z if name=='order' else z[:,1:-1]
    v[:]=v[:,rng.permutation(v.size(1))].clone()
   if name=='local' and j==0 or name=='background' and j==1:z.zero_()
   if name=='wick':
    z[:,:,1]=z[:,:,0].clamp_min(0);z[:,:,2]=z[:,:,0].clamp_max(0)
   if name=='mirror':z[:]=-z[:,:,[0,2,1,3]].clone()
   if name=='flat':z[:]=z.mean(1,keepdim=True).clone()
  v=run(x,y);r=v[:,2]+v[:,3]
  rec.append([name,i,abs(r-out.score).mean(),(p.argmax(1)!=v.argmax(1)).mean()*100,1-6*((out.score.rank()-pd.Series(r,index=q.index).rank())**2).sum()/len(q)/(len(q)**2-1)])
  if i==0:out[name]=r
z=b0[:,1:-4,3];out['trend']=abs(z[:,-1]-z[:,0])/np.maximum(np.ptp(z,axis=1),1e-6)
out['localMove']=abs(a[:,-1,3]-a[:,-13,3])/q.atr
out['signed']=out.score*np.sign(q.side*(a[:,-1,3]-a[:,-13,3]))
out.to_csv(O/'scores.csv')
f=pd.DataFrame(rec,columns='test seed change flip rho'.split()).groupby('test').mean().drop(columns='seed')
f.to_csv(O/'probe.csv')
print(f.round(3));print(out.score.describe())
guard()



