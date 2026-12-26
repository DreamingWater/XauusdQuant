from pathlib import Path
import pandas as pd,numpy as np
from sklearn.metrics import f1_score,confusion_matrix
R=Path(__file__).resolve().parent;z=np.load(R/'data.npz');q=np.load(R/'result.npz');a=z['a'];te=z['yr']==2025
l=np.array([['urd'.index(c) for c in s] for s in (R/'labels.txt').read_text(encoding='utf-8-sig').split()])
assert l.shape==(48,3)
d=pd.DataFrame(dict(id=np.arange(1,49),utc=pd.to_datetime(z['time'][a],utc=True),eye1=l[:,0],eye10=l[:,1],eye20=l[:,2],hours=z['N'][a].sum(1)))
rows=[]
for k,j in zip(['old','day','two','month','daily'],[1,0,1,2,2]):
 y=l[:,j];p=q[k].argmax(1);rule='—'
 if k!='old':
  r=q[k+'rule'];rule=round(f1_score(r[te],p[te],average='macro'),3)
  d[k+'rule']=r[a];p=p[a]
 d[k]=p
 cm=confusion_matrix(y,p,labels=[0,1,2])
 rows.append([k,rule,sum(y==p),round(f1_score(y,p,average='macro'),3),*[f'{u}/{v}' for u,v in zip(cm.diagonal(),cm.sum(1))],sum(y==r[a]) if k!='old' else '-'])
m=pd.DataFrame(rows,columns='模型 规则F1 目视命中 目视宏F1 涨 横 跌 直接规则命中'.split())
print(m.to_string(index=False));print(d.hours.min(),d.hours.max(),sum(d.eye10!=d.eye20));print(d[d.eye20!=d.daily][['id','eye20','month','daily','dailyrule']])
d.to_csv(R/'audit.csv',index=False);m.to_csv(R/'scores.csv',index=False,encoding='utf-8-sig')
print(sum(d.daily==d.month),sum((d.eye20==d.daily)&(d.daily==d.month)))
