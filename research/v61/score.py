import sys
from pathlib import Path
U=Path(__file__).resolve().parent;sys.path.insert(0,str(U.parent/'v60'))
from metrics import *
q=np.load(U/'work.npz');e=np.load(U/'emb.npz')
labels=np.array([['urd'.index(c) for c in r] for r in (U/'blind.txt').read_text(encoding='utf-8-sig').split()])
ids,first=np.unique(q['order'],return_index=True);dup=np.setdiff1d(np.arange(90),first);print('repeat',(labels[dup]==labels[first[q['order'][dup]]]).sum(0))
s,h=labels[first].T;print('counts',np.bincount(s),np.bincount(h))
P={}
for k in ['oldL','oldB']+K:
 ps=[]
 for seed in (58,59,60):
  tag=k+str(seed);x=e[tag]
  if k.startswith('old'):ps.append(x);continue
  a=np.load(R/(tag+'.npz'))['emb'];reg=probe(a)[1]
  m=make_pipeline(StandardScaler(),LogisticRegression(C=reg,max_iter=1000)).fit(a[tr],v[tr]);ps.append(m.predict_proba(x))
 P[k]=np.mean(ps,0)
L=np.load(U/'long.npy');H=L[q['a']-(q['year']<2025).sum()]
P['pair']=(P['oldL']+P['Aplus'])/2
P['mix']=(P['oldL']+P['Aplus']+P['C']+P['D'])/4
P['middle']=.8*P['mix']+.2*P['oldB']
P['long']=.8*P['mix']+.2*H
P['both']=.6*P['mix']+.2*H+.2*P['oldB']
P['LC']=(P['oldL']+P['C'])/2
d=pd.DataFrame(dict(id=first+1,utc=pd.to_datetime(q['time'],utc=True),short=s,background=h,rule=q['base'],Hrule=q['y'][q['a']],H=H.argmax(1)))
for k,p in P.items():d[k]=p.argmax(1)
d['agree']=d.H==d.mix
d['votes']=np.stack([d[k]==d.mix for k in ['oldL','Aplus','C','D']]).sum(0)
for k in d.columns[4:-2]:
 a=h if k in ['H','Hrule'] else s
 print(k,sum(a==d[k]),round(f(a,d[k]),3))
print('joint',sum((d.mix==s)&(d.H==h)),sum(s!=h),sum(d.H!=d.mix))
print('cross',pd.crosstab(d.agree,d.mix==s),pd.crosstab(d.votes,d.mix==s))
print('H',confusion_matrix(h,d.H),'mix',confusion_matrix(s,d.mix))
print('H rule',f(q['y'][q['year']==2025],L.argmax(1)))
d.to_csv(U/'audit.csv',index=False);np.savez(U/'prob.npz',**P,H=H)

