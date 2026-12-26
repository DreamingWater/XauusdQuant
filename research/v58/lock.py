from pathlib import Path
import numpy as np,pandas as pd
from sklearn.metrics import cohen_kappa_score
R=Path(__file__).parent
d=np.load(R/'data.npz');T=pd.to_datetime(d['T'],utc=True)
g=pd.DataFrame(dict(utc=T,month=T.month))
for s,o in enumerate(d['orders']):
 v=np.array((R/f'pass{s}.txt').read_text().split())[o.argsort()]
 g[f'id{s}']=o.argsort()+1
 for i,k in enumerate('LB'):g[k+str(s)]=[q[i] for q in v]
for k in 'LB':
 a,b=g[k+'0'],g[k+'1'];g[k]=a.where(a==b,'?')
 print(k,(a==b).sum(),cohen_kappa_score(a,b),pd.crosstab(a,b),pd.crosstab(g.month,g[k]))
g.to_csv(R/'labels.csv',index=False)
