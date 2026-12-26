from pathlib import Path
import pandas as pd,numpy as np
from PIL import Image,ImageDraw
R=Path(__file__).resolve().parent;z=np.load(R.parent/'v63/data.npz');D=z['D'];ix=z['idx'];yr=z['year'];T=z['T']
dates=pd.to_datetime(z['dates']);e=ix[:,-1];sel=np.where((e>=24)&(dates[e-24].year==yr)&((dates[e]-dates[e-24]).days<=41))[0]
rng=np.random.default_rng(644)
old=np.load(R.parent/'v63/data.npz');prev=np.r_[T[old['a']],pd.DatetimeIndex(pd.read_csv(R.parent/'v62/audit.csv').utc).asi8]
a=np.array([rng.choice(g) for y in range(2022,2026) for g in np.array_split(sel[(yr[sel]==y)&~np.isin(T[sel],prev)],24)])
o=rng.permutation(np.r_[np.arange(96),rng.choice(96,12,False)])
np.savez(R/'split.npz',sel=sel,a=a,o=o)
print(np.unique(yr[sel],return_counts=True))
for page in range(3):
 im=Image.new('RGB',(1392,990),'white');d=ImageDraw.Draw(im)
 for j,u in enumerate(o[page*36:page*36+36]):
  x=j%4*348;y=j//4*110;d.rectangle((x,y,x+347,y+109),outline='#d1dbe8')
  d.text((x+1,y+1),str(page*36+j+1),fill='black')
  b=D[e[a[u]]-24:e[a[u]]+1].reshape(-1,4);p=b[:,3];p=np.r_[b[np.where(np.isfinite(p))[0][0],0],p]
  def py(c):return y+100-92*(c-np.nanmin(p))/(np.nanmax(p)-np.nanmin(p))
  for h in [np.nanmin(p[:461]),np.nanmax(p[:461])]:d.line((x+22,py(h),x+344,py(h)),'#cdd5dd')
  d.line((x+261,y+5,x+261,y+104),'#ccd2cd')
  for s,t,col in [(0,461,'#144da0'),(460,576,'#b04117')]:
   d.line([((x+22+239*k/460 if k<=460 else x+261+(k-460)*82/115),py(p[k])) for k in range(s,t) if np.isfinite(p[k])],col,1)
 im.save(R/f'b{page}.png')
