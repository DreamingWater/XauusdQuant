import numpy as np,pandas as pd
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
R=Path(__file__).resolve().parent
z=np.load(R.parent/'v60/batch.npz');w=z['w'];ts=z['ts'];t=pd.to_datetime(ts,utc=True)
assert t.max().year==2025 and t.is_monotonic_increasing
h=np.stack([w[:,1,0],w[:,1:,1].max(1),w[:,1:,2].min(1),w[:,-1,3]],1)
idx=np.arange(229,len(w));idx=idx[(ts[idx]-ts[idx-229])<18*86400e9]
H=h[idx[:,None]+np.arange(-229,1)].reshape(-1,46,5,4)
X=np.stack([H[:,:,0,0],H[:,:,:,1].max(2),H[:,:,:,2].min(2),H[:,:,-1,3]],2)
def rule(x):
 r=(x[:,-1,3]-x[:,0,0])/(x[:,:,1].max(1)-x[:,:,2].min(1)).clip(.001)
 return np.where(r>.45,0,np.where(r<-.45,2,1))
old=pd.DatetimeIndex(pd.read_csv(R.parent/'v59_probe/results.csv').time).asi8
rng=np.random.default_rng(617)
ok=np.array([min(abs(ts[i]-old))>=3600e9 for i in idx])
a=[]
for m in range(1,13):
 for b in rng.permutation(6):
  q=np.where(ok&(t[idx].year==2025)&(t[idx].month==m)&(t[idx].hour//4==b))[0]
  a.append(rng.choice(q))
a=rng.permutation(a);order=rng.permutation(np.r_[np.arange(72),rng.choice(72,18,replace=False)])
np.savez(R/'work.npz',idx=idx,x=X,y=rule(X),year=t[idx].year.to_numpy(),a=a,order=order,short=w[idx[a]],time=ts[idx[a]],base=rule(w[idx[a],1:]))
print(len(idx),np.unique(t[idx].year,return_counts=True))
for page in range(3):
 im=Image.new('RGB',(1200,810),'white');d=ImageDraw.Draw(im)
 for j,v in enumerate(order[page*30:page*30+30]):
  i=idx[a[v]];x=j%5*240;y=j//5*135;d.rectangle((x,y,x+239,y+134),outline='#ccddee')
  d.text((x+2,y+2),str(page*30+j+1),fill='black')
  u=w[i,1:];lo=u.min();hi=u.max()
  def py(p):return y+57-52*(p-lo)/(hi-lo)
  for k,(o,hi1,lo1,c) in enumerate(u):
   xx=x+30+k*17;col='#c83221' if c>=o else '#007055'
   d.line((xx,py(hi1),xx,py(lo1)),col,2);d.rectangle((xx-5,min(py(o),py(c)),xx+5,max(py(o),py(c))+1),col)
  l=np.r_[h[i-229,0],h[i-229:i+1,3]];d.line([(x+4+k,y+128-61*(p-l.min())/np.ptp(l)) for k,p in enumerate(l)],'#274d98',1)
 im.save(R/f'blind{page}.png')
