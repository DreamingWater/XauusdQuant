from pathlib import Path
import pandas as pd,numpy as np
R=Path(__file__).resolve().parent;P=R.parent
v=pd.read_csv(R/'oos.csv');d=pd.read_csv(R/'signals.csv',parse_dates=['time'])
e=pd.read_csv(R/'events.csv');assert d.id.nunique()==len(d)==12395 and d.year.between(2016,2025).all()
assert not e.duplicated(['id','band']).any() and (e.minute<=30).all()
assert np.allclose(v.net,v.gross-v.cost) and np.allclose(v.lateNet,v.lateGross-v.lateCost)
assert (v.entryMin>v.minute).all() and (v.lateMin>v.minute+2).all()
z=pd.read_csv(P/'v72/pred.csv');z=z[(z.delay==0)&(z.end==120)].set_index('id')
assert np.allclose(v.alert,z.loc[v.id,'alert'])
q=pd.read_csv(P/'v73/tick.csv');q=q[(q.delay==0)&(q.band!='D10')&(q.band!='A15')]
for k,t in q.groupby('band'):
 b=e[e.band==k].set_index('id')
 assert np.allclose(b.trigger,t.set_index('id').loc[b.index,'trigger'])
 assert np.allclose(b.direction,t.set_index('id').loc[b.index,'first'])
 assert np.array_equal(b.sweep,t.set_index('id').loc[b.index,'both'])
g=pd.read_parquet(P/'r7_run/grid.parquet');assert g.index.max().year==2025
rows=[]
for j in [45,60,90,120]:
 h=g.reindex(d.time.iloc[v.id]+pd.Timedelta(minutes=j,seconds=1))
 mid=(h.bid+h.ask).values/2000;sp=(h.ask-h.bid).values/2000
 for name,t in [('touch',v),('compress',v[v.compress]),('accel',v[v.accel]),('safe',v[v.safe]),('strong',v[v.safe&(v.extendP>=.5)])]:
  late=name in ['compress','accel']
  idx=t.index;entry=t.late if late else t.entry
  end=g.reindex(d.time.iloc[t.id]+pd.Timedelta(minutes=120,seconds=1))
  y=(t.lateNet if late else t.net)+((mid[idx]-(end.ask+end.bid).values/2000)*t.direction-sp[idx]+(end.ask-end.bid).values/2000)*10000/entry
  if j==120:assert np.allclose(y,t.lateNet if late else t.net)
  for k,b in t[t.high].groupby('band'):
   a=y.loc[b.index]
   rows.append([name,k,j,len(b),a.mean(),(a.groupby(b.year).mean()>0).sum(),a.nsmallest(len(a)-5).mean()])
f=pd.DataFrame(rows,columns='rule band end n mean years trim'.split());f.to_csv(R/'horizon.csv',index=False)
print(f.nlargest(5,'mean').round(3))
count=0
for mon in ['2016-01','2022-06','2025-12']:
 m=pd.read_parquet(P/'ticks/development'/(mon+'.parquet'),columns=['timestamp','bid','ask'])
 ts=m.timestamp.array.as_unit('ms').asi8;b=m.bid.to_numpy();a=m.ask.to_numpy()
 for r in e[e.id.isin(d.id[d.time.dt.strftime('%Y-%m')==mon])].itertuples():
  ms=d.time[r.id].value//1000000+1000
  i,j=ts.searchsorted([ms,ms+7200000],'right')
  k=i+np.flatnonzero(abs(a[i:j]+b[i:j]-a[i]-b[i])>=r.D*2000)[0]
  assert abs((ts[k]-ms)/60000-r.minute)<1e-8
  for extra,net in [(1000,r.net),(121000,r.lateNet)]:
   l=ts.searchsorted(ts[k]+extra,'right')
   raw=b[j]-a[l] if r.direction==1 else b[l]-a[j]
   assert abs(raw*20000/(a[l]+b[l])-3-net)<1e-6
   count+=1
print('fills',count)
