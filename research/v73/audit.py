from pathlib import Path
import pandas as pd,numpy as np
R=Path(__file__).resolve().parent;P=R.parent
d=pd.read_csv(R/'signals.csv',parse_dates=['time'])
v=pd.read_csv(R/'oos.csv');q=pd.read_csv(R/'tick.csv');z=pd.read_csv(P/'v72/pred.csv')
assert len(d)==d.id.nunique()==12395 and d.year.between(2016,2025).all()
assert v.groupby('id').size().eq(10).all() and v.id.nunique()==7329
assert np.allclose(v.alert,v[['id','delay']].merge(z[z.end==120],on=['id','delay']).alert)
assert np.allclose(q.gross,(q['fill']-q.entry)*1e4/q.entry)
assert np.allclose(q.long-q.short,2*q.gross)
assert ((q.long+q.short)<=-6+1e-7).all()
assert np.array_equal(q['first']==0,q.maxabs<1000*q.D)
assert (q[q['first']==0].both==False).all()
assert (v.sort_values('D').groupby(['id','delay']).minute.diff().dropna()>=0).all()
assert np.allclose(v.pred,np.where(v.dir==1,v.long,v.short))
assert np.allclose(v.loc[v.delay==0,'orig'],v.loc[v.delay==0,'base'])
g=pd.read_parquet(P/'r7_run/grid.parquet')
for delay in [0,15]:
 t=v[v.delay==delay]
 b=g.reindex(d.time.iloc[t.id]+pd.Timedelta(minutes=delay,seconds=1))
 assert np.allclose(t.entry,(b.ask+b.bid).values/2000)
 h=t[t['first']==0];assert np.allclose(h.orig,h.origExit)
n=0
for month in ['2016-01','2022-06','2025-12']:
 data=pd.read_parquet(P/'ticks/development'/(month+'.parquet'),columns=['timestamp','bid','ask'])
 T=data.timestamp.array.as_unit('ms').asi8;M=(data.ask.values+data.bid.values)*.0005
 for r in q[q.id.isin(d.id[d.time.dt.strftime('%Y-%m')==month])].itertuples():
  ms=d.time[r.id].value//1000000+1000
  i,e=np.searchsorted(T,[ms+r.delay*60000,ms+7200000],side='right')
  h=M[i:e+1];dif=np.rint((h-h[0])*2000)/2000
  pos=np.flatnonzero(dif>=r.D-1e-9);neg=np.flatnonzero(dif<=-r.D+1e-9)
  k=min(pos[0] if pos.size else len(h),neg[0] if neg.size else len(h))
  assert r.first==(np.sign(dif[k]) if k<len(h) else 0)
  fill=min(e,np.searchsorted(T,T[min(i+k,e)]+1001))
  assert abs(M[fill]-r.fill)<1e-6;n+=1
print('checked',n)
rows=[]
for (j,k),t in v.groupby(['delay','band']):
 for tag,h in [('all',t),('high',t[t.alert>=.6]),('low',t[t.alert<.6])]:
  b=h[h['first']!=0];old=np.where(b.special>.5,1,-1)
  rows.append([j,k,tag,len(h),len(b)/len(h),(old==b['first']).mean(),(b.dir==b['first']).mean(),(b.side==b['first']).mean(),np.where(h.special>.5,h.long,h.short).mean(),h.pred.mean(),(abs(h.trigger-h['fill'])*1e4/h.entry).mean()])
f=pd.DataFrame(rows,columns='delay band subset n hit old model event oldNet newNet drift'.split())
f.to_csv(R/'comparison.csv',index=False);print(f[f.band=='D5'].round(3).to_string(index=False))
