import sys
from pathlib import Path
O=Path(__file__).resolve().parent;P=O.parent
sys.path.insert(0,str(P/'v77g'))
from current_guard import guard
import pandas as pd,numpy as np,base64
from PIL import Image,ImageDraw,ImageFont
guard()
def read(k):return pd.read_csv(O/(k+'.csv'))
e=read('events').set_index('id').join(pd.read_parquet(O/'trades.parquet',filters=[('delay','=',1000),('n','=',30)]).set_index('id'))
e['hour']=e.snap%24
out=[];pairs=[];rng=np.random.default_rng(777)
for (yr,h),g in e.groupby(['year','hour']):
 c=g[g.w==0]
 for w,v in g[g.w>0].groupby('w'):
  ids=c.index.values.copy()
  for row in v.sort_values('D').itertuples():
   if not len(ids):break
   dist=abs(np.log(e.atr.values[ids]/row.atr))
   gap=abs(e.snap.values[ids]-row.snap)
   d=np.where((gap>=24)&(dist<np.log(1.5)),dist+gap/87600,np.inf)
   j=d.argmin()
   if np.isfinite(d[j]):
    pairs.append((w,row.Index,ids[j]));ids=np.delete(ids,j)
p=pd.DataFrame(pairs,columns=['w','event','control']);p.to_csv(O/'matched.csv',index=False)
for w,v in p.groupby('w'):
 assert v.event.is_unique and v.control.is_unique
 l=e.loc[v.event];r=e.loc[v.control];diff=l.net.values-r.net.values
 out.append([w,len(v),l.net.mean(),r.net.mean(),diff.mean(),(pd.Series(diff).groupby(l.year.values).mean()>0).sum()])
m=pd.DataFrame(out,columns='w size actual ctrl delta positive'.split());print(m);m.to_csv(O/'cross.csv',index=False)
print(read('summary').groupby('delay').avg.agg(['size','max']))
guard()
