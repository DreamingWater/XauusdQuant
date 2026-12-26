from pathlib import Path
import sys,pandas as pd,numpy as np,torch as t
from torch import nn
O=Path(__file__).resolve().parent;P=O.parent
sys.path.insert(0,str(P/'v77g'))
from current_guard import guard
guard()
t.set_grad_enabled(False);t.set_num_threads(2)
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
def infer(D):
 global A,B
 a0=window(m,D,5,range(-48,1));b0=window(b,D,15,range(-32,1))
 mask=np.isfinite(a0).all((1,2))&np.isfinite(b0).all((1,2))
 A=feat(a0[mask]).reshape(-1,4);B=feat(b0[mask]).reshape(-1,4)
 res={}
 for k in 'LBS':
  probs=[]
  for seed in [58,59,60]:
   net=Net(k);net.load_state_dict(t.load(R/f'{k}{seed}.pt',map_location='cpu',weights_only=True));net.eval()
   probs.append(t.cat([net(j).softmax(1) for j in t.arange(len(A)//48).split(256)]).numpy())
  res[k]=np.mean(probs,axis=0)
 return mask,res

z=np.load(P/'v63/data.npz')
sel=np.load(P/'v64/split.npz')['sel'];test=sel[z['year'][sel]>=2022]
T=z['T'][test]//1000000
assert np.all(np.diff(T)>0) and z['year'].max()==2025
pp=np.mean([np.load(P/f'v64/mirror{i}.npz')['p'] for i in [58,59,60]],axis=0)
assert len(pp)==len(T)
q=pd.read_csv(O/'events.csv')
q=q[q.year>=2022].copy()
j=T.searchsorted(q.D.values,'right')-1
mask=(j>=0)&(q.D.values-T[j]<=96*3600000)
q.loc[mask,'asof']=T[j[mask]]
for k,name in [(2,'long20'),(3,'long5')]:
 q.loc[mask,name]=pp[j[mask],k].argmax(1)
q.loc[mask,'longScore']=pp[j[mask],3,0]-pp[j[mask],3,2]
assert (q['asof'].dropna()<=q.loc[q['asof'].notna(),'D']).all()
v=q[q.year>=2024].copy()
v['bar']=v.D//300000;v=v.drop_duplicates('bar')
mask,res=infer(v.D.values)
for k,prob in res.items():
 q[k]=(q.D//300000).map(dict(zip(v.bar.values[mask],prob.argmax(1))))
 q[k+'conf']=(q.D//300000).map(dict(zip(v.bar.values[mask],prob.max(1))))
q.to_csv(O/'scores.csv',index=False)
print(q.groupby('year')[['D','long5','L']].count())
guard()


