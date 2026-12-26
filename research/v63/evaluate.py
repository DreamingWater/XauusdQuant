from pathlib import Path
import numpy as np,pandas as pd
from sklearn.metrics import f1_score,confusion_matrix
R=Path(__file__).resolve().parent;V=R.parent/'v62'
z=np.load(R/'data.npz');a=z['a'];o=z['o'];te=z['year']==2025;T=z['T'][te];q=np.searchsorted(T,z['T'][a])
lab=np.array(['urd'.index(c) for c in ''.join((R/'blind.txt').read_text(encoding='utf-8-sig').split())]).reshape(60,4)
_,i=np.unique(o,return_index=True);y=lab[i];assert len(set(a))==48
print('repeat',np.sum(lab==y[o],0)-48)
v=np.load(V/'data.npz');old=np.load(V/'result.npz');g=pd.read_csv(V/'audit.csv')
j=np.searchsorted(T,v['time'][v['a']]);assert np.array_equal(T[j],v['time'][v['a']]) and not set(q)&set(j)
oy=g[['eye1','eye10','eye20']].values
ind=np.searchsorted(v['time'],T[q]);assert np.array_equal(v['time'][ind],T[q])
r=np.load(R/'rules.npz');Y=r['y'][te]
def f(y,p):return f1_score(y,p,labels=[0,1,2],average='macro',zero_division=0)
def metric(y,p):return [sum(y==p),f(y,p)]
scores=[];train=[];pred={};past=[];shapes=[];smooth=np.load(R/'smooth.npz')
for k in [0,2,4,6]:
 vals=[];ps=[];ss=[]
 for seed in [58,59,60]:
  tag=f'm{k}_{seed}';r0=np.load(R/(tag+'.npz'));vals.append(r0['log'].max());ps.append(r0['p']);ss.append(smooth[tag])
  train.append([k,seed,int(r0['count']),float(r0['sec']),r0['log'].argmax()+1,vals[-1],*[np.mean(p[q].argmax(2)==y) for p in r0['p'].transpose(1,0,2,3)]])
 p=np.mean(ps,0).argmax(-1);s=np.mean(ss,0).argmax(-1);shapes.append([k,*np.mean(s==r['smooth'][te],0)])
 for b,mode in enumerate(['S','F']):
  key=str(k)+mode;pred[key]=p[:,b]
  scores.append([key,np.mean(vals),*np.sum(p[q,b]==y,0),np.mean(p[q,b]==y),np.mean([f(y[:,c],p[q,b,c]) for c in range(4)]),np.mean([f(Y[:,c],p[:,b,c]) for c in range(4)])])
  past.append([key,*np.sum(p[j,b][:,[0,2,3]]==oy,0)])
for name,u in [('oldRule',r['old'][te]),('newRule',Y)]:
 pred[name]=u;scores.append([name,None,*np.sum(u[q]==y,0),np.mean(u[q]==y),np.mean([f(y[:,c],u[q,c]) for c in range(4)]),None])
 past.append([name,*np.sum(u[j][:,[0,2,3]]==oy,0)])
df=pd.DataFrame(scores,columns='model val d1 d5 d10 d20 acc macro proxy'.split());print(df.round(3).to_string(index=False))
best=df.iloc[:8:2].sort_values('val',ascending=False).iloc[0].model[:-1]
print('best',best)
for k in ['day','two','month','daily']:
 c={'day':0,'two':2,'month':3,'daily':3}[k];u=old[k].argmax(1);print(k,sum(u[ind]==y[:,c]),sum(u[v['a']]==oy[:,[0,2,3].index(c)]))
print('prior',past)
rows=[]
for l,n in enumerate([1,5,10,20]):
 for id0,b in enumerate(q):
  rows.append([i[id0]+1,pd.to_datetime(T[b],utc=True),n,y[id0,l],*[u[b,l] for u in pred.values()]])
for name,d in [('scores',df),('history',pd.DataFrame(past,columns='model d1 d10 d20'.split())),('train',pd.DataFrame(train,columns='k seed params seconds epoch val solo fused'.split())),('audit',pd.DataFrame(rows,columns=['id','utc','days','visual',*pred])),('smooth',pd.DataFrame(shapes,columns='k d1 d5 d10 d20'.split()))]:d.to_csv(R/(name+'.csv'),index=False)
for c in range(4):print(confusion_matrix(y[:,c],pred[best+'F'][q,c],labels=[0,1,2]))
