from net import *
import csv
guard();test=gpu(np.where(yr==2025)[0]);out=[]
# reflect prices in log space, swap highs/lows
X[:]=-X[:,:,[0,2,1,3]];A[:]=-A[:,[1,0,2]]
for k in [0,2,4,6]:
 ps=[];base=[]
 for seed in [58,59,60]:
  tag=f'm{k}_{seed}';m=Model(k).cuda();m.load_state_dict(t.load(R/(tag+'.pt'),weights_only=True))
  ps.append(infer(m,test));base.append(np.load(R/(tag+'.npz'))['p'])
 y=np.mean(base,0).argmax(-1);v=np.mean(ps,0).argmax(-1)
 for b in range(2):
  h=Y[yr==2025,3]==0
  row=[str(k)+'SF'[b],*np.mean(2-y[:,b]==v[:,b],0),int(sum(y[h,b,3]==0)),int(sum(v[h,b,3]==2))]
  out.append(row);print(row)
with open(R/'mirror.csv','w',newline='') as f:
 w=csv.writer(f);w.writerow('model day five ten twenty up down'.split());w.writerows(out)
guard()
