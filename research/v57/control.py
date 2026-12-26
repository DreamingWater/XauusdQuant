import os
for v in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[v]='1'
from pathlib import Path
exec(Path(__file__).with_name('train.py').read_text(encoding='utf-8-sig').split("for name,n,k in zip")[0].replace("np.savez(R/'truth.npz',ts=D[te].asi8,y=y[te],w=w[te],year=D.year.values[te])","assert np.array_equal(np.load(R/'truth.npz')['y'],y[te])"))
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import normalized_mutual_info_score
def measure(x1,x2):
 sc=StandardScaler().fit(x1)
 km=KMeans(8,n_init=10,random_state=57).fit(sc.transform(x1))
 return normalized_mutual_info_score(y[te[::3]],km.predict(sc.transform(x2)))
rows=[]
for name,n,k in zip('ABCDEFGH',[12,24,30,48,72,24,48,48],[0,0,0,0,0,16,32,32]):
 t.manual_seed(57)
 model=Model(n,k,name=='H').cuda().eval()
 @t.no_grad()
 def get(idx):
  return t.cat([model(h)[1] for h in t.tensor(idx,device='cuda').split(512)]).cpu().numpy()
 def raw(idx):
  o,h,l,c=w[idx].transpose(2,0,1)
  return (np.stack([c-o,h-o,l-o],2)/np.maximum(np.sqrt(np.mean((c-o)**2,axis=1)),1e-8)[:,None,None]).reshape(len(idx),-1)
 if name=='A':print('raw12',measure(raw(tr[::12]),raw(te[::3])))
 v=measure(get(tr[::12]),get(te[::3]))
 print(name,v);rows.append([name,v])
pd.DataFrame(rows,columns=['model','randomNMI']).to_csv(R/'random.csv',index=False)
guard()
