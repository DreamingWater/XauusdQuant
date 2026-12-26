from train import *
z=np.load(R/'batch.npz');ix=z['y']==2025
w=z['w'][ix].astype(float);o,h,l,c=w[:,1:].transpose(2,0,1)
a=o[:,:1];d=np.diff(np.c_[a,c]);g=o-np.c_[a,c[:,:-1]]
def truth(v):
 p=np.c_[v[:,1,0],v[:,1:,3]];u=np.diff(p);m=abs(u);s=m.sum(1).clip(1e-9)
 return np.stack([np.digitize(abs(u.sum(1))/s,[.13,.36]),np.digitize(np.linalg.norm(u,axis=1)/p[:,0]*1e4,z['cut']),np.digitize(m@np.arange(1,13)/s,[5.9,7.1])],1)
def modify(u,order=None):
 def take(x):return x if order is None else np.take_along_axis(x,order,1)
 v=w.copy();cc=a+take(u).cumsum(1);oo=np.c_[a,cc[:,:-1]]+g
 v[:,1:]=np.stack([oo,np.maximum(oo,cc)+take(h-np.maximum(o,c)),np.minimum(oo,cc)-take(np.minimum(o,c)-l),cc],2)
 assert np.allclose(cc[:,-1],c[:,-1])
 return v
s=np.argsort(abs(d));b=a[:,:,None]
W=np.stack([w,modify(2*d-d.mean(1,keepdims=True)),b+2*(w-b),modify(d,s[:,::-1]),modify(d,s),b+.5*(w-b)])
Y=np.stack(list(map(truth,W)));assert np.array_equal(Y[0],z['l'][ix])
assert (W[:,:,1:,1]>=W[:,:,1:,2]).all()
print([(Y[i]!=Y[0]).sum(0) for i in range(1,6)])
@t.no_grad()
def run():
 guard();X=feat(W.reshape(-1,13,4));out={}
 for k in ['A','Aplus','B','C','C4','D']:
  preds=[]
  for seed in [58,59,60]:
   tag=k+str(seed);net=Model(k).cuda();net.load_state_dict(t.load(R/(tag+'.pt'),weights_only=True));net.eval()
   p=t.cat([net(x).softmax(-1) for x in X.split(512)]).cpu().numpy().reshape(6,len(w),3,3)
   assert np.allclose(p[0],np.load(R/(tag+'.npz'))['p'],atol=.0001)
   preds.append(p)
  out[k]=np.mean(preds,axis=0).argmax(-1)
 np.savez(R/'stress.npz',Y=Y,W=W,**out);guard()
if __name__=='__main__':run()
