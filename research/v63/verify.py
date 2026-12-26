from net import *
from hashlib import sha256
guard()
assert sha256((R/'blind.txt').read_bytes()).hexdigest().startswith('441fba08')
te=gpu(np.where(yr==2025)[0])
assert np.isfinite(X.cpu().numpy()).all()
print('masked',(~M).sum().item());out={}
with t.no_grad():
 for k in [0,2,4,6]:
  for seed in [58,59,60]:
   tag=f'm{k}_{seed}';m=Model(k).cuda()
   m.load_state_dict(t.load(R/(tag+'.pt'),weights_only=True))
   saved=np.load(R/(tag+'.npz'))['p'];q=infer(m,te);err=abs(q-saved).max()
   assert np.isfinite(q).all() and np.allclose(q,saved,atol=1e-5)
   r=m(te[:64])[0];X[~M]=55
   assert t.allclose(m(te[:64])[0],r,atol=1e-5)
   X[~M]=0
   old=I[te[:64],:10].clone();I[te[:64],:10]=0
   assert t.allclose(m(te[:64])[0][:,:3],r[:,:3],atol=1e-5)
   I[te[:64],:10]=old
   out[tag]=t.cat([m(q)[1].softmax(-1) for q in te.split(128)]).cpu().numpy()
   print(tag,err)
np.savez(R/'smooth.npz',**out);guard()
