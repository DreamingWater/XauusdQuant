from fit import *
import hashlib
guard()
assert np.array_equal(n.z['idx'][test]-5,prev)
assert max(yr[train])<min(yr[val]) and max(yr[val])<min(yr[test]) and max(yr)==2025
assert ix[test].min()-5>ix[val].max() and ix[test].min()-6>=ix[val].max() # prior close allowed
assert len(np.unique(test))==841
assert np.array_equal(np.sort(np.unique(s['o'])),np.arange(96))
for mode in ['base','gap','aug','mirror','deep']:
 for seed in [58,59,60]:
  tag=mode+str(seed);m=Model(6 if mode=='deep' else 4).cuda()
  m.load_state_dict(t.load(R/(tag+'.pt'),weights_only=True));saved=np.load(R/(tag+'.npz'))['p'];p=predict(m,mode)
  assert np.allclose(p,saved,atol=1e-5) and np.array_equal(p.argmax(-1),saved.argmax(-1))
  assert np.allclose(p.sum(2),1)
  # perturb all later days for several background cutoffs
  if seed==58:
   old=n.I;n.I=old-5
   for row in [2,205,700]:
    k=prev[row,-1]+1;orig=n.A[k:k+5].clone();n.A[k:k+5]=99
    now=infer(m,T[row:row+1])[0,0,3];n.A[k:k+5]=orig
    assert np.allclose(now,p[row,0],atol=2e-4)
   n.I=old
  print(tag,float(abs(p-saved).max()))
guard()

