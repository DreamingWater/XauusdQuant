from pathlib import Path
import pandas as pd,numpy as np
P=Path(__file__).resolve().parent
x=pd.read_parquet(P.parent/'bars_checked/train_2016_2025/M5.parquet',filters=[('timestamp','>=',pd.Timestamp('2021-01-01',tz='UTC')),('timestamp','<',pd.Timestamp('2026-01-01',tz='UTC'))])
x=x[x.full_minutes&x.in_23h_window&~x.ambiguous_close&~x.ambiguous_open]
t=pd.DatetimeIndex(x.available_utc);c=(x.bid_close.values+x.ask_close.values)/2
assert t.is_unique and t.is_monotonic_increasing
i=np.where(t.minute==0)[0];i=i[(i>96)&(i+12<len(t))];i=i[(t[i+12]-t[i-96]==pd.Timedelta(hours=9))&(t[i+12].year==t[i-96].year)&(t[i+12].year<=2025)]
w=c[i[:,None]+np.arange(-96,13)];p=w[:,:85];s=np.sign(p[:,-1]-p[:,0])
prior=p*s[:,None];width=np.maximum(np.ptp(p,axis=1),1e-8);move=prior[:,-1]-prior[:,0]
j=(move>=.45*width)&(s*(w[:,96]-w[:,84])<0)
w=w[j];width=width[j];s=s[j];move=move[j];i=i[j];prior=prior[j];z=w*s[:,None]
pull=(z[:,84]-z[:,96])/move;pos=(z[:,96]-prior.min(1))/width
level=prior[:,-25:].min(1);depth=(level-z[:,96])/width
broken=z[:,85:97]<level[:,None]
state=np.select([~broken.any(1),~broken[:,-1],broken[:,-3:].all(1)],['intact','reclaim','sustain'],'fresh')
g=pd.DataFrame(dict(time=t[i],year=t[i].year,side=s,pull=pull,pos=pos,depth=depth,state=state,
ratio=pd.cut(pull,[-np.inf,.25,.5,1,np.inf],labels=['a','b','c','d']),
location=pd.cut(pos,[-np.inf,0,.333,.667,1,np.inf],labels=['outside','low','mid','high','beyond']),
breach=pd.cut(depth,[-np.inf,0,.1,.25,np.inf],labels=['none','shallow','medium','deep'])))
for h in (6,12):
 f=z[:,96+h]-z[:,96];g['resume'+str(h)]=f>0;g['norm'+str(h)]=f/width
g['recover']=z[:,97:].max(1)>=z[:,84]
g['still']=z[:,-1]<level
g.to_csv(P/'structure.csv',index=False)
np.save(P/'windows.npy',w)
out=[]
for name in ['ratio','location','state','breach']:
 for yr in [0,*range(2021,2026)]:
  for k,h in g[g.year==yr if yr else g.year>0].groupby(name,observed=True):
   out.append([name,yr,k,len(h),*h[['resume6','resume12','norm12','recover','still']].mean()])
f=pd.DataFrame(out,columns='group year bin N r30 r60 ret recover still'.split())
f.to_csv(P/'bins.csv',index=False);print(len(g));print(f[f.year==0].round(3).to_string(index=False));print(f[(f.group=='state')&(f.year!=0)].pivot(index='year',columns='bin',values='r60').round(3))
