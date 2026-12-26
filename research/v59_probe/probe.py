from pathlib import Path
R=Path(__file__).resolve().parent
src=(R.parent/'v59/train.py').read_text(encoding='utf-8-sig')
exec(src[:src.index('rows=[]')].replace('R=Path(__file__).resolve().parent;',"""R=Path(__file__).resolve().parent.parent/'v59';"""))
P=R.parent/'v59_probe';g=pd.read_csv(R/'pred.csv')
rng=np.random.default_rng(600);rows=[];scores=[];details={}
test=(g.year==2025).values
print('union',((g.L<0)|(g.B<0)).sum())
for k,W,n in [('L',a,12),('B',b,32)]:
 ids=np.load(P/(k+'.npy'));text=''.join((P/(k+'.txt')).read_text().split())
 assert len(ids)==len(text)
 g[k+'hd']=-2;g.loc[ids,k+'hd']=['?urd'.index(v)-1 for v in text]
 g[k+'mix']=np.where(g[k]<0,g[k+'hd'],g[k])
 print(k,g.loc[ids,k+'hd'].value_counts().to_dict())
 nets=[]
 for seed in (58,59,60):
  net=Net(k).cuda();net.load_state_dict(t.load(R/f'{k}{seed}.pt',weights_only=True));nets.append(net.eval())
 @t.no_grad()
 def run(w=None,perm=None):
  global A,B
  v=feat(W if w is None else w)
  if perm is not None:v[:,-n:]=v[:,-n:][t.arange(len(g))[:,None],perm]
  if k=='L':A=v.reshape(-1,4)
  else:B=v.reshape(-1,4)
  return t.stack([net(x).softmax(1) for net in nets]).mean(0).cpu().numpy()
 base=run();pred=base.argmax(1);assert (g[k+'new']==pred).all()
 for j,s in enumerate('urd'):g[k+'p'+s]=base[:,j]
 start=W[:,-n,0];end=W[:,-1,3];delta=end-start;sign=np.sign(delta)
 def record(tag,ps):
  q=np.array(ps);flip=q.argmax(2)!=pred
  tv=abs(q-base).sum(2)*.5
  for period,m in [('all',np.ones(len(g),bool)),('2025',test)]:
   rows.append([k,tag,period,flip[:,m].mean(),tv[:,m].mean(),(q[:,m].argmax(2)==1).mean()])
  g[k+tag]=flip.mean(0)
 record('base',[base])
 record('shuffle',[run(perm=t.rand(len(g),n,device='cuda').argsort(1)) for _ in range(20)]) if False else None
 t.manual_seed(612)
 record('shuffle',[run(perm=t.rand(len(g),n,device='cuda').argsort(1)) for _ in range(20)])
 record('reverse',[run(perm=t.arange(n-1,-1,-1,device='cuda').expand(len(g),n))])
 for tag,f in [('half',.5),('double',2)]:
  w=start[:,None,None]+(W-start[:,None,None])*f
  record(tag,[run(w)])
 w=W.copy();w[:,-n:,1]=w[:,-n:,[0,3]].max(2);w[:,-n:,2]=w[:,-n:,[0,3]].min(2)
 record('noWick',[run(w)])
 q=np.arange(n+1)/n
 raw=np.c_[start,W[:,-n:,3]];res=raw-start[:,None]-delta[:,None]*q
 for tag,curve in [('linear',q),('early',np.minimum(q*4,1)),('late',np.maximum(4*q-3,0)),('zig',q+np.sin(q*6*np.pi)*.45),('rough',None)]:
  c=start[:,None]+delta[:,None]*q+2*res if curve is None else start[:,None]+delta[:,None]*curve
  c[:,0]=start;c[:,-1]=end
  w=W.copy();o=c[:,:-1];cl=c[:,1:]
  w[:,-n:]=np.stack([o,np.maximum(o,cl),np.minimum(o,cl),cl],2)
  assert np.array_equal(w[:,-1,3],end)
  prob=run(w);record(tag,[prob]);g[k+tag+'out']=prob.argmax(1)
  if tag=='early':early=prob
  if tag=='late':print(k,'early vs late',np.mean(early[test].argmax(1)!=prob[test].argmax(1)),abs(early[test]-prob[test]).sum(1).mean()/2)
 # scalar thresholds selected 2021-23 only
 rat=delta/start*1e4
 for tag,val in [('endpoint',rat),('range',delta/np.ptp(raw,axis=1)),('eff',delta/np.abs(np.diff(raw)).sum(1)),('rms',delta/np.linalg.norm(np.diff(raw),axis=1))]:
  train=(g.year<2024)&(g[k]>=0)
  def classify(th):return np.where(abs(val)<=th,1,1-sign).astype(int)
  th=max(np.quantile(abs(val[train]),np.arange(0,1,.01)),key=lambda f:np.mean(pred[train]==classify(f)[train]))
  g[k+tag+'pred']=classify(th)
  print(k,tag,round(th,4),np.mean(pred[test]==classify(th)[test]))
 for name in ['new','endpointpred','rangepred','effpred','rmspred']+(['V57','V58'] if k=='L' else []):
  for col in [k,k+'hd',k+'mix']:
   m=test&(g[col]>=0);y=g.loc[m,col];p=g.loc[m,k+name if name[0]!='V' else name]
   scores.append([k,name,col,len(y),sum(y==p),np.mean(y==p),f1_score(y,p,average='macro')])
g.to_csv(P/'results.csv',index=False)
pd.DataFrame(rows,columns='task probe period flip TV flat'.split()).to_csv(P/'tests.csv',index=False)
pd.DataFrame(scores,columns='task method label N correct acc macro'.split()).to_csv(P/'scores.csv',index=False)
guard()
