from pathlib import Path
import pandas as pd,numpy as np
R=Path(__file__).resolve().parent;P=R.parent
d=pd.read_csv(R/'signals.csv',parse_dates=['time']);v=pd.read_csv(R/'oos.csv')
assert d.id.nunique()==12395 and len(v)==18713 and not v.duplicated(['id','band']).any()
assert d.year.between(2016,2025).all() and v.year.between(2021,2025).all()
assert np.allclose(v.net1000,v.net+3)
assert np.allclose(v.net1000+v.spreadBP,v.gross)
assert np.array_equal(v.accel,v.y120)
for j in [0,100,300,1000,2000]:assert (v['delay'+str(j)]>j).all()
assert np.isfinite(v.filter(regex='^(tick|simple|f[0-9])')).all().all()
t=v[(v.band=='D5')&v.high&v.safe&(v.extendP>=.5)]
assert len(t)==347
rows=[]
for name,b in [('V74',t),('V75',v[(v.band=='D5')&v.high&(v.tick120>=v.tickCut120)])]:
 for lag in [0,100,300,1000,2000]:
  for y,u in pd.concat([b,b.assign(year=0)]).groupby('year'):
   a=u['net'+str(lag)]
   rows.append([name,lag,y,len(a),a.mean(),a.mean()-1,a.mean()-3,a.nsmallest(len(a)-5).mean(),u['slip'+str(lag)].mean(),u['delay'+str(lag)].median()])
f=pd.DataFrame(rows,columns='name lag year n cap fee1 net trim slip ms'.split());f.to_csv(R/'breakEven.csv',index=False);print(f[f.year==0].round(3).to_string(index=False))
count=0
for month in ['2021-02','2023-05','2025-12']:
 b=pd.read_parquet(P/'ticks/development'/(month+'.parquet'),columns=['timestamp','ask','bid'])
 ts=b.timestamp.array.as_unit('ms').asi8
 for r in v[v.time.str.startswith(month)].itertuples():
  for h in [30,60,120,300]:
   i,j,k=np.searchsorted(ts,[r.stamp,r.stamp+500*h,r.stamp+1000*h],side='right')-1
   l=np.searchsorted(ts,r.stamp)
   while l<i and abs((b.ask.iat[l]+b.bid.iat[l])/2000-r.ref)<r.D-1e-9:l+=1
   assert abs((b.ask.iat[l]+b.bid.iat[l])/2000-r.trigger)<1e-8
   w=b.iloc[l:k+1];mid=(w.ask.to_numpy()+w.bid.to_numpy())/2000;u=(mid-r.ref)*r.direction
   if abs(u[-1]-1.25*r.D)>1e-8 and abs(2*u[j-l]-u[0]-u[-1])>1e-8:
    assert getattr(r,'y'+str(h))==int(u[-1]-u[j-l]>max(0,u[j-l]-u[0])+1e-9 and u[-1]>=1.25*r.D and u.min()>1e-9)
    count+=1
print('checked',count)
