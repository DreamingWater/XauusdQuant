from pathlib import Path
import pandas as pd,numpy as np
R=Path(__file__).resolve().parent;P=R.parent
l=pd.read_csv(R/'levels.csv',parse_dates=['time'])
m=pd.read_csv(P/'v76/states.csv',parse_dates=['time'],low_memory=False)
d=pd.read_csv(P/'v64/all.csv',parse_dates=['utc'])
g=pd.read_parquet(P/'r7_run/grid.parquet');assert g.index.max().year==2025
bars=pd.read_parquet(P/'bars_checked/train_2016_2025/M5.parquet').set_index('available_utc')
c=(bars.bid_close+bars.ask_close)/2
r=l[l.method=='V3'].copy();r.method='Random';r.distance=np.random.default_rng(77).permutation(r.distance.values);r.level=r.price-r.distance*r.atr*r.side
r[['M5','M15','H1','H4']]=0
o=l[l.method=='V3'].copy();o.method='Mirror';o.side=-o.side;o.level=2*o.price-o.level;o[['M5','M15','H1','H4']]=0
v=pd.concat([l,r,o],ignore_index=True)
v=v.merge(m[['time','L','B','both','state','event','year']],on='time')
v=pd.merge_asof(v.sort_values('time'),d[['utc','mirrorF5','mirrorF20']],left_on='time',right_on='utc',direction='backward',tolerance=pd.Timedelta(hours=90))
v['confluence']=v.M5+v.H1+v.H4
T=pd.DatetimeIndex(v.time).asi8[:,None]+np.arange(1,25)*300000000000
tt=pd.to_datetime(T.flatten(),utc=True)
C=c.reindex(tt).values.reshape(T.shape)
q=g.reindex(tt+pd.Timedelta(seconds=1))
A,B=[q[k].values.reshape(T.shape)/1000 for k in ['ask','bid']]
s=v.side.values
ok=np.isfinite(C+A+B).all(1)
delta=(C[:,:12]-v.level.values[:,None])*s[:,None]/v.atr.values[:,None]
hit=delta<=.2;idx=hit.argmax(1);i=np.arange(len(v))
good=hit.any(1)&(delta[i,idx]>=-.2)
v['valid']=ok;v['touch']=hit.any(1);v['trade']=ok&good
v['minute']=np.where(good,(idx+1)*5,np.nan)
def calc(k):
 return np.where(s==1,B[i,k+12]-A[i,k],B[i,k]-A[i,k+12])*20000/(A[i,k]+B[i,k])-3
v['net']=np.where(v.trade,calc(idx),np.nan)
v['control']=np.where(ok,calc(np.zeros(len(v),dtype=int)),np.nan)
v['short']=v.both|((v.L==1-s)&(v.B!=1+s))
v['long']=v.mirrorF5.notna()&(v.mirrorF5!=1+s)&(v.mirrorF20!=1+s)
v['joint']=v['short']&v['long']
v.to_csv(R/'out.csv',index=False)
rows=[];annual=[]
def record(k,b):
 b=b[b.valid];t=b[b.trade];y=t.net
 if not len(t):return
 yr=y.groupby(t.year).mean()
 rows.append([k,len(b),b.touch.mean(),len(t),t.time.dt.date.nunique(),(y>0).mean(),y.mean()+3,y.mean(),y.sum()/len(b),y.nsmallest(len(y)-5).mean() if len(y)>5 else np.nan,(yr>0).sum(),t.control.mean(),b.control.mean()])
 for year,u in t.groupby('year'):annual.append([k,year,len(u),u.net.mean()])
for k,b in v.groupby('method'):
 record(k,b);record(k+'-25',b[b.year==2025])
 if k=='V3':
  record('MTF',b[b.confluence>=2])
  for name,mask in [('short',b['short']),('long',b['long']),('joint',b.joint),('range',b.both),('multi',b.confluence>=2),('allFilters',b.joint&(b.confluence>=2))]:
   record(name+'-25',b[(b.year==2025)&mask])
u=v[(v.year==2025)&v.valid].drop_duplicates('time').copy()
grid=g.reindex(u.time+pd.Timedelta(seconds=1));fin=g.reindex(u.time+pd.Timedelta(minutes=60,seconds=1))
for name,key in [('M5','L'),('M15','B'),('5day','mirrorF5'),('20day','mirrorF20')]:
 side=1-u[key].values
 y=np.where(side==1,fin.bid.values-grid.ask.values,grid.bid.values-fin.ask.values)*20000/(grid.bid.values+grid.ask.values)-3
 mask=np.isfinite(side+y)&(side!=0)
 t=u[mask].copy();t['trade']=True;t['touch']=False;t['net']=y[mask];t['control']=np.nan
 record(name+'Only-25',t)
a=pd.DataFrame(rows,columns='group n touch trades days win spread net per trim years paired noLevel'.split())
a.to_csv(R/'scores.csv',index=False);pd.DataFrame(annual,columns=['group','year','n','net']).to_csv(R/'annual.csv',index=False)
print(a.round(2).to_string(index=False))
