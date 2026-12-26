from pathlib import Path
import pandas as pd,numpy as np
R=Path(__file__).resolve().parent
d=pd.read_csv(R/'signals.csv');d=d[d.status=='test']
v=pd.read_csv(R/'oos.csv');z=pd.read_csv(R.parent/'v72/pred.csv')
z=z[(z.delay==15)&(z.end==120)].set_index('id')
d['v72']=d.id.map(z.orig)
rows=[]
for k,b in [('All',d),('E6',d[d.event==6]),('E7',d[d.event==7]),('Pos',d[d.focus]),('P6',d[d.focus&(d.event==6)]),('P7',d[d.focus&(d.event==7)])]:
 t=v[v.id.isin(b.id)&(v.band=='D5')&v.high]
 for name,u in [('touch',t),('strong',t[t.safe&(t.extendP>=.5)])]:
  if not len(u):continue
  h=b.set_index('id').loc[u.id]
  rows.append([k,name,len(b),len(u),*b[['base','Avg','v72','origExit']].mean(),u.net.sum()/len(b),*h[['base','Avg','v72','origExit']].mean(),u.net.mean()])
f=pd.DataFrame(rows,columns='group rule N n base avg delayed first per matched70 matched71 matched72 matched73 net'.split());f.to_csv(R/'comparison.csv',index=False)
print(f.round(2).head(4).to_string(index=False))
print(d.date.nunique(),len(v));print(pd.read_csv(R/'counts.csv').query("band=='D5' and gate=='high'").round(3))
