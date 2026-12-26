from train import *
@t.no_grad()
def run():
 guard()
 z=np.load(R/'batch.npz');year=z['y'];i=np.where((year>=2024)|(np.arange(len(year))%4==0))[0]
 w=z['w'][i];a=w[:,1,0];p=np.c_[a,w[:,1:,3]];d=np.diff(p)
 signed=(p-a[:,None])*np.where(p[:,-1]>=a,1,-1)[:,None]
 pull=(np.maximum.accumulate(signed,axis=1)-signed).max(1)/np.ptp(p,axis=1).clip(1e-9)
 turns=(d[:,1:]*d[:,:-1]<0).sum(1)
 shock=abs(d).max(1)/a*1e4
 X=feat(w);r={'end':np.stack([(p[:,-1]-a)/a*1e4,abs(p[:,-1]-a)/a*1e4],1),'year':year[i],'truth':np.stack([pull,shock,turns],1)}
 for k in ['A','Aplus','B','C','C4','D']:
  for seed in [58,59,60]:
   tag=k+str(seed);net=Model(k).cuda();net.load_state_dict(t.load(R/(tag+'.pt'),weights_only=True));net.eval()
   r[tag]=t.cat([net.enc(h) for h in X.split(512)]).cpu().numpy()
 np.savez(R/'rep.npz',**r);guard()
if __name__=='__main__':run()
