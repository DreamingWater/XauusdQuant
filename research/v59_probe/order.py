from pathlib import Path
exec(Path(__file__).with_name('probe.py').read_text(encoding='utf-8-sig').split(' record(\x27base')[0].split('for k,W,n in')[0])
out=[]
for k,W,n in [('L',a,12),('B',b,32)]:
 nets=[]
 for seed in (58,59,60):
  net=Net(k).cuda();net.load_state_dict(t.load(R/f'{k}{seed}.pt',weights_only=True));nets.append(net.eval())
 @t.no_grad()
 def infer(w):
  global A,B
  if k=='L':A=feat(w).reshape(-1,4)
  else:B=feat(w).reshape(-1,4)
  return t.stack([net(x).softmax(1) for net in nets]).mean(0).cpu().numpy()
 raw=infer(W);pred=raw.argmax(1)
 v=pd.read_csv(P/'results.csv')[k+'mix'].values
 m=test&(v>=0)
 w=W[:,-n:];c=w[:,:,3];op=w[:,:,0];jump=op-np.c_[op[:,0],c[:,:-1]]
 body=c-op;shape=w-op[:,:,None]
 for mode in ['random','inner','front','back','flat','straightWicks']:
  probs=[]
  for i in range(30 if mode in ['random','inner'] else 1):
   h=rng.random(body.shape)
   if mode=='inner':h[:,0]=-1;h[:,-1]=2
   if mode in ['front','back']:h=abs(body)*(-1 if mode=='front' else 1)
   order=h.argsort(1);u=np.arange(len(g))[:,None]
   if mode in ['flat','straightWicks']:
    line=np.linspace(op[:,0],c[:,-1],n+1).T
    if mode=='flat':line[:]=op[:,0,None]
    o=line[:,:-1];cl=line[:,1:]
    high=np.maximum(o,cl);low=np.minimum(o,cl)
    if mode=='straightWicks':
     high+=w[:,:,1]-np.maximum(op,c);low+=w[:,:,2]-np.minimum(op,c)
    new=np.stack([o,high,low,cl],2)
   else:
    close=op[:,0,None]+np.cumsum(body[u,order]+jump,axis=1)
    new=shape[u,order]+(close-body[u,order])[:,:,None]
   if mode!='flat':assert np.allclose(new[:,0,0],op[:,0]) and np.allclose(new[:,-1,3],c[:,-1])
   X=W.copy();X[:,-n:]=new
   prob=infer(X);probs.append(prob)
   if i==0 and mode=='inner':np.savez(P/(k+'example.npz'),w=w,new=new,p=raw,q=prob)
  z=np.array(probs);y=z.argmax(2)
  out.append([k,mode,(pred[m]==v[m]).mean(),(y[:,m]==v[m]).mean(),(y[:,test]!=pred[test]).mean(),abs(z[:,test]-raw[test]).sum(2).mean()/2])
f=pd.DataFrame(out,columns='task mode base agree flip tv'.split());print(f.round(4));f.to_csv(P/'order.csv',index=False);guard()
