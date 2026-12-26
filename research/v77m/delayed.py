from pathlib import Path
import pandas as pd,numpy as np
O=Path(__file__).resolve().parent
d=pd.read_csv(O/'paths.csv')
k=pd.read_csv(O.parent/'v77k/signals.csv').query("h==30 and delay==1000 and side==-1 and cheap and risk")
g=d[d.uid.isin(k.uid)]
f=g[g.stage=='false'].merge(g[g.stage=='wait15'],on=['uid','delay'],suffixes=('','2'))
assert (f.D2==f.uid.map(k.set_index('uid').touch)+900000).all()
z=f[f.D>=f.D2][d.columns]
b=g[g.stage=='wait15'].merge(f[f.D<f.D2][['uid','delay']],on=['uid','delay'])
out=[]
for lag,x in pd.concat([z,b]).sort_values('D').groupby('delay'):
 last=0
 for r in x.itertuples():
  if r.D>last:out.append(r._asdict());last=r.exit
a=pd.DataFrame(out)
a.to_csv(O/'delayed.csv',index=False)
print(len(k),a.groupby(['delay','year']).net.agg(['size','sum']),a.groupby('delay').net.sum())
print(a.groupby('delay').net.apply(lambda y:y.sum()-y.nlargest(3).sum()))

