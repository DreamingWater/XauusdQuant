from pathlib import Path
s=Path(__file__).with_name('order.py').read_text(encoding='utf-8-sig')
exec(s[:s.index(' for mode in')]+'''
 for factor in [0.5,1,2]:
  probs=[]
  start=op[:,0];delta=c[:,-1]-start
  for mode in ['even','cluster','late','alternating']:
   pulse=np.zeros((len(g),n))
   if mode=='even':pulse[:,::4]=1
   if mode=='cluster':pulse[:,:n//4]=1
   if mode=='late':pulse[:,-n//4:]=1
   if mode=='alternating':pulse[:,1::4]=1
   steps=delta[:,None]*pulse/(n//4)
   close=start[:,None]+np.cumsum(steps,axis=1)
   o=close-steps
   wick=np.mean(w[:,:,1]-w[:,:,2]-abs(body),axis=1)[:,None]*.5*factor
   X=W.copy();X[:,-n:]=np.stack([o,np.maximum(o,close)+wick,np.minimum(o,close)-wick,close],2)
   probs.append(infer(X))
  for tag,q in zip(['cluster','late','phase'],probs[1:]):
   z=probs[0];out.append([k,factor,tag,np.mean(q[test].argmax(1)!=z[test].argmax(1)),abs(q[test]-z[test]).sum(1).mean()/2])
''')
f=pd.DataFrame(out,columns='task wick mode flip tv'.split());print(f.round(4));f.to_csv(P/'rhythm.csv',index=False)
guard()
