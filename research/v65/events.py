from pathlib import Path
import sys,numpy as np,pandas as pd,hashlib
R=Path(__file__).resolve().parent;root=R.parent;sys.path.insert(0,str(root/'factor_deep3'))
from guard import guard
def trends(D):
 c=D[:,:,3];v=np.isfinite(c);a=D[np.arange(len(D)),v.argmax(1),0];r=np.nanmax(D[:,:,1],1)-np.nanmin(D[:,:,2],1)
 u=v.cumsum(1)/v.sum(1)[:,None]
 def avg(m):return np.nanmean(np.where(m,c,np.nan),1)
 score=(.35*(c[:,-1]-a)+.45*(avg(u>.75)-avg(u<=.25))+.20*(avg(u>.9)-avg(u<=.1)))/r
 # valid within-segment moves, first valid bar after gap starts at its open
 prev=np.c_[np.full(len(c),np.nan),c[:,:-1]]
 steps=c-np.where(np.isfinite(prev),prev,D[:,:,0])
 eff=abs(np.nansum(steps,1))/np.nansum(abs(steps),1)
 assert np.all(eff<=1.000001)
 return score,eff
def inputs():
 z=np.load(root/'v63/data.npz');D=z['D'];dates=pd.to_datetime(z['dates']);q=np.arange(19,len(D));d=D[q[:,None]+np.arange(-19,1)].reshape(len(q),-1,4)
 score,eff=trends(d)
 cut=(dates[q]+pd.Timedelta(hours=17)).tz_localize('America/New_York').tz_convert('UTC')
 good=(np.isfinite(d[:,:,3]).sum(1)>=400)&((dates[q]-dates[q-19]).days<=34)&np.isfinite(d[:,-1,3])
 bg=pd.DataFrame(dict(asof=cut,score=score,eff=eff,good=good))
 x=pd.read_parquet(root/'bars_checked/train_2016_2025/M15.parquet')
 x=x[x.full_minutes&x.in_23h_window&~x.ambiguous_open&~x.ambiguous_close]
 t=pd.DatetimeIndex(x.available_utc);assert t.is_unique and t.is_monotonic_increasing and max(t.year)==2025
 m=pd.DataFrame({k:(x['bid_'+k].values+x['ask_'+k].values)/2 for k in ['open','high','low','close']},index=t)
 m['lo']=m.low.shift().rolling(32).min();m['hi']=m.high.shift().rolling(32).max()
 m['prev']=m.close.shift();m['start']=m.close.shift(5)
 keep=(t.dayofweek<5)&(t.hour>=2)&(t.hour*60+t.minute<=900)&((t-t.to_series().shift(32))==pd.Timedelta(hours=8))
 v=pd.merge_asof(m[keep].rename_axis('time').reset_index(),bg,left_on='time',right_on='asof',direction='backward',tolerance=pd.Timedelta(hours=90))
 v=v[v.good.eq(True)].copy().reset_index(drop=True)
 assert (v.asof if False else v['asof']<v.time).all()
 v['state']=np.where(v.score>.30,1,np.where(v.score<-.30,-1,0))
 w=v.hi-v.lo;assert (w>0).all()
 v['width']=w/v.prev*1e4;v['position']=(v.close-v.lo)/w
 p=v.position;u=(v.prev-v.lo)/w;a=(v.prev-v.start)/w;b=p-u;inside=p.between(0,1);s=v.state
 flags=[(s==1)&(a<=-.15)&(u<=.6)&(b>=.03)&inside,(s==-1)&(a>=.15)&(u>=.4)&(b<=-.03)&inside,
 (s==0)&(v.high>=v.hi-.05*w)&(p<=.9)&(v.close<v.open)&inside,(s==0)&(v.low<=v.lo+.05*w)&(p>=.1)&(v.close>v.open)&inside,
 (s>=0)&(p>=1.03),(s<=0)&(p<=-.03),(s==1)&(p<=-.03),(s==-1)&(p>=1.03)]
 assert np.max(np.sum(flags,axis=0))<=1
 v['event']=np.select(flags,range(1,9),0);v['side']=np.array([0,1,-1,-1,1,1,-1,-1,1])[v.event]
 v['date']=v.time.dt.strftime('%Y-%m-%d');v['slot']=v.time.dt.hour*60+v.time.dt.minute;v['quarter']=v.time.dt.year*4+v.time.dt.quarter
 return v
def build():
 guard();v=inputs();e=v[v.event>0].drop_duplicates(['event','date']).copy()
 e['id']=np.arange(len(e));e['exclusive']=False;until=pd.Timestamp('2015',tz='UTC')
 for i,t in e.time.items():
  if t>=until:e.loc[i,'exclusive']=True;until=t+pd.Timedelta(minutes=242)
 pools={k:g for k,g in v[v.event==0].groupby(['quarter','slot','state'])}
 used=set();pairs=[]
 for r in e.itertuples():
  g=pools.get((r.quarter,r.slot,r.state));best=None;dist=1e9
  if g is not None:
   for date,t,width in zip(g.date,g.time,g.width):
    if date==r.date or (r.event,date) in used or not 2/3<=width/r.width<=1.5:continue
    delta=abs(np.log(width/r.width))
    if delta<dist:best=(date,t);dist=delta
  if best:used.add((r.event,best[0]))
  pairs.append(best[1] if best else pd.NaT)
 e['control']=pairs
 v.to_parquet(R/'candidates.parquet');e.to_csv(R/'events.csv',index=False);e.to_parquet(R/'events.parquet')
 print(len(v),len(e),e.exclusive.sum(),e.groupby('event').control.agg(['size','count']))
 for p in ['protocol.txt','events.parquet']:print(p,hashlib.sha256((R/p).read_bytes()).hexdigest())
 guard()
if __name__=='__main__':build()
