from pathlib import Path
import numpy as np,pandas as pd
from PIL import Image,ImageDraw
R=Path(__file__).resolve().parent
x=pd.read_parquet(R.parent/'bars_checked/train_2016_2025/M5.parquet')
assert x.index.is_unique and x.index.is_monotonic_increasing
x=x[x.full_minutes&x.in_23h_window&~x.ambiguous_open&~x.ambiguous_close]
assert x.available_utc.max().year<=2025
p=pd.DataFrame({k:(x['bid_'+k]+x['ask_'+k])/2 for k in ['open','high','low','close']})
assert (p.index.minute%5==0).all() and (p.index.second==0).all()
g=p.groupby(p.index.floor('h'));h=g.agg(dict(open='first',high='max',low='min',close='last'))
h=h[g.size()==12];t=h.index.tz_convert('America/New_York').tz_localize(None)
day=(t+pd.Timedelta(hours=6)).normalize();slot=(t.hour-18)%24
assert max(slot)<23 and not pd.MultiIndex.from_arrays([day,slot]).duplicated().any()
dates=day.unique();D=np.full((len(dates),23,4),np.nan);D[dates.get_indexer(day),slot]=h.values
M=np.isfinite(D[:,:,0]);N=M.sum(1)
i=np.arange(19,len(D));i=i[M[i,-1]&(N[i]>=20)&((dates[i]-dates[i-19]).days<=34)]
idx=i[:,None]+np.arange(-19,1);X=D[idx];year=dates[i].year.to_numpy();T=(dates[i]+pd.Timedelta(hours=17)).tz_localize('America/New_York').tz_convert('UTC')
assert T.max().year==2025
old=pd.to_datetime(pd.read_csv(R.parent/'v62/audit.csv').utc,utc=True)
rng=np.random.default_rng(631)
cand=np.where((year==2025)&~T.isin(old))[0];a=rng.permutation([rng.choice(b) for b in np.array_split(cand,48)])
o=rng.permutation(np.r_[np.arange(48),rng.choice(48,12,False)])
print(len(h),len(D),sum(M[:,0]&(dates.year==2025)),sum(M[:,0]),np.unique(year,return_counts=True),sum(N==23),len(cand))
np.savez(R/'data.npz',D=D,idx=idx,T=T.asi8,year=year,a=a,o=o,dates=dates.asi8)
h.to_csv(R/'H1.csv')
for page in range(3):
 im=Image.new('RGB',(1240,960),'white');d=ImageDraw.Draw(im)
 for r,j in enumerate(o[page*20:page*20+20]):
  x=r%4*310;y=r//4*192;d.rectangle((x,y,x+309,y+191),outline='#ccdeec');d.text((x+2,y+1),str(20*page+r+1),fill='black')
  for k,n in enumerate([1,5,10,20]):
   b=X[a[j],-n:].reshape(-1,4);b=b[np.isfinite(b[:,0])];v=np.r_[b[0,0],b[:,3]]
   d.line([(x+21+283*l/(len(v)-1),y+44+47*k-40*(c-v.min())/np.ptp(v)) for l,c in enumerate(v)],['#007755','#345bb7','#7a3693','#b34d20'][k],1)
 im.save(R/f'blind{page}.png')
