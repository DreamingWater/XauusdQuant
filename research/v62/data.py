import numpy as np,pandas as pd
from pathlib import Path
from PIL import Image,ImageDraw
R=Path(__file__).resolve().parent
z=np.load(R.parent/'v60/batch.npz');w=z['w'];ts=z['ts'];t=pd.to_datetime(ts,utc=True)
h=np.stack([w[:,1,0],w[:,1:,1].max(1),w[:,1:,2].min(1),w[:,-1,3]],1)
local=t.tz_convert('America/New_York').tz_localize(None)
day=(local+pd.Timedelta(hours=6)).normalize()
days=[];ends=[];ns=[]
for dt in day.unique():
 i=np.where(day==dt)[0]
 i=i[local.hour[i]!=18]
 if not len(i):continue
 assert len(i)<=23
 # retain all available bars, pad with final close
 x=h[i];days.append(np.vstack([x,np.full((23-len(i),4),x[-1,-1])]))
 ends.append(i[-1]);ns.append(len(i))
D=np.array(days);ends=np.array(ends);ns=np.array(ns)
j=np.arange(19,len(D));j=j[(ns[j]>=20)&(local.hour[ends[j]]==17)&((ts[ends[j]]-ts[ends[j-19]])<=34*86400e9)]
X=D[j[:,None]+np.arange(-19,1)];Y=t.year[ends[j]].to_numpy()
assert max(Y)==2025
old=np.load(R.parent/'v61/work.npz')
rng=np.random.default_rng(624);test=np.where((Y==2025)&np.isin(ends[j],old['idx']))[0]
a=rng.permutation(test[np.linspace(0,len(test)-1,48).astype(int)])
print(np.unique(Y,return_counts=True),ns[j[a]].min())
np.savez(R/'data.npz',X=X,yr=Y,a=a,ix=ends[j],time=ts[ends[j]],N=ns[j[:,None]+np.arange(-19,1)])
for page in range(2):
 im=Image.new('RGB',(1200,960),'white');p=ImageDraw.Draw(im)
 for r,i in enumerate(a[24*page:24*page+24]):
  x=r%4*300;y=r//4*160;p.rectangle((x,y,x+299,y+159),outline='#ccddee');p.text((x+1,y+1),str(page*24+r+1),fill='black')
  for k,n in enumerate([1,10,20]):
   u=X[i,-n:].reshape(-1,4);v=np.r_[u[0,0],u[:,3]]
   p.line([(x+21+274*b/(len(v)-1),y+49+52*k-46*(c-v.min())/np.ptp(v)) for b,c in enumerate(v)],['#006755','#2344aa','#ab4725'][k],1)
 im.save(R/f'view{page}.png')
