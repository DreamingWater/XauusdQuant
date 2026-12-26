from pathlib import Path
import pandas as pd,numpy as np
from sklearn.metrics import cohen_kappa_score
R=Path(__file__).parent;d=np.load(R/'data.npz');T=pd.to_datetime(d['T'],utc=True)
g=pd.DataFrame(dict(time=T,year=T.year))
for s,o in enumerate(d['orders']):
 a=np.array(list(''.join((R/f'p{s}.txt').read_text().split()).replace('v','7')),int)[o.argsort()]-1
 g[f'id{s}']=o.argsort()+1;g[f'L{s}']=a%3;g[f'B{s}']=a//3
for k in 'LB':
 a,b=g[k+'0'],g[k+'1'];print(k,(a==b).sum(),cohen_kappa_score(a,b),pd.crosstab(a,b))
 g[k]=a.where(a==b,-1)
 print(pd.crosstab(g.year,g[k]))
g.to_csv(R/'locked.csv',index=False)
