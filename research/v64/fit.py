import sys,time,copy
from pathlib import Path
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R.parent/'v63'))
import net as n
from net import t,np,F,nn,gpu,guard,Model,f,infer,D,ix,Y,yr,E
s=np.load(R/'split.npz');sel=s['sel'];train=sel[yr[sel]<=2020];val=sel[yr[sel]==2021];test=sel[yr[sel]>=2022]
B=gpu(train);V=gpu(val);T=gpu(test);prev=ix[test]-5
def target(x):
 c=x[:,:,3];v=np.isfinite(c);a=x[np.arange(len(x)),v.argmax(1),0];r=np.nanmax(x[:,:,1],1)-np.nanmin(x[:,:,2],1)
 u=v.cumsum(1)/v.sum(1)[:,None]
 def avg(m):return np.nanmean(np.where(m,c,np.nan),1)
 slope=(avg(u>.75)-avg(u<=.25))/r
 net=(c[:,-1]-a)/r
 rank=(avg(u>.9)-avg(u<=.1))/r
 score=.35*net+.45*slope+.20*rank
 return np.where(score>.30,0,np.where(score<-.30,2,1))
new=np.stack([target(D[ix[:,-l:]].reshape(len(ix),-1,4)) for l in n.wins],1)
a=n.a.copy();a[1:]=n.last[:-1]
X=gpu(np.nan_to_num(np.arcsinh(1000*np.log(D/a[:,None,None]))).astype('f'))
A=gpu(np.stack([np.arcsinh(1000*np.log(u/a)) for u in [np.nanmax(D[:,:,1],1),np.nanmin(D[:,:,2],1),n.last]],1).astype('f'))
base=n.X,n.A;alt=X,A;mir=-X[:,:,[0,2,1,3]],-A[:,[1,0,2]]
S=gpu((E>np.median(E[train],0)).astype('int64'))
def choose(mode,flip=False):n.X,n.A=base if mode=='base' else mir if flip else alt
def predict(m,mode):
 choose(mode);u=infer(m,T)
 before=n.I;n.I=before-5
 try:b=infer(m,T)
 finally:n.I=before
 return np.stack([b[:,0,3],u[:,0,1],b[:,1,3],u[:,1,1]],1)
if __name__=='__main__':
 guard();print(t.cuda.get_device_name(),len(train),len(val),len(test))
 for seed in [58,59,60]:
  for mode,k in [('base',4),('gap',4),('mirror',4),('deep',6)]:
   tag=mode+str(seed);p=R/(tag+'.npz')
   if p.exists():continue
   start=time.time();t.manual_seed(seed);m=Model(k).cuda();opt=t.optim.AdamW(m.parameters(),lr=.0008);sch=t.optim.lr_scheduler.CosineAnnealingLR(opt,16,eta_min=.00008)
   y=Y if mode in ['base','gap'] else new;Z=gpu(y.astype('int64'));best=-1;log=[]
   for ep in range(16):
    m.train();perm=B[t.randperm(len(B),generator=t.Generator().manual_seed(seed*100+ep))]
    for ii,b in enumerate(perm.split(128)):
     flip=mode in ['mirror','deep'] and (ep+ii)%2==1;choose(mode,flip);p0,s0,r=m(b);z=2-Z[b] if flip else Z[b]
     ce=lambda x,y:F.cross_entropy(x.flatten(0,1),y.flatten())
     loss=ce(p0,z)+ce(r,z)+.15*ce(s0,S[b]);opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(m.parameters(),1);opt.step()
    sch.step();choose(mode);v=infer(m,V)[:,0].argmax(-1);score=np.mean([f(y[val,l],v[:,l]) for l in [1,3]]);log.append(score)
    if score>best:best=score;state=copy.deepcopy(m.state_dict())
   m.load_state_dict(state);q=predict(m,mode);assert np.isfinite(q).all()
   t.save(state,R/(tag+'.pt'));np.savez(p,p=q,log=log,seconds=time.time()-start)
   print(tag,round(best,3),round(time.time()-start,1),flush=True);guard()
