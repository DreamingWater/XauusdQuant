from events import *
import pyarrow as pa,pyarrow.parquet as pq
def run():
 guard()
 assert hashlib.sha256((R/'events.parquet').read_bytes()).hexdigest()=='24720651f1564d882c736fe7a0834ae43fad5dc1bf56bea655e051d7f1cd1e88'
 e=pd.read_parquet(R/'events.parquet')
 g=pd.read_parquet(root/'r7_run/grid.parquet');late=pd.read_parquet(root/'mechanism_run/delay.parquet')
 assert g.index.max().year==late.index.max().year==2025
 rows=[]
 for ctl in [0,1]:
  for h in [30,60,120,240]:
   x=e[e.control.notna()] if ctl else e
   u=pd.DatetimeIndex(x.control if ctl else x.time)+pd.Timedelta(seconds=1);v=u+pd.Timedelta(minutes=h)
   assert (u.date==v.date).all()
   q=g.reindex(u);p=g.reindex(v);l=late.reindex(u)
   def perf(q):
    ia=q.ask.values;ib=q.bid.values;oa=p.ask.values;ob=p.bid.values;mid=(ia+ib)/2
    gross=x.side.values*((oa+ob)/2-mid)*1e4/mid;spread=(ia-ib+oa-ob)*5000/mid
    return gross,spread,gross-spread-3
   gross,spread,net=perf(q)
   rows.append(pd.DataFrame(dict(id=x.id.values,event=x.event.values,side=x.side.values,control=ctl,h=h,signal=u-pd.Timedelta(seconds=1),entry=q.when.values,exit=p.when.values,bid=q.bid.values/1000,ask=q.ask.values/1000,exitBid=p.bid.values/1000,exitAsk=p.ask.values/1000,gross=gross,spread=spread,net=net,delay=perf(l)[2],delayed=l.when.values,exclusive=x.exclusive.values)))
 d=pd.concat(rows,ignore_index=True);d['status']=np.select([d.entry.isna(),d.exit.isna()],['noEntry','noExit'],'ok')
 d.to_parquet(R/'endpoints.parquet')
 print(d.groupby(['control','status']).size(),flush=True)
 man=pd.read_csv(root/'R1_QA/train_2016_2025.csv');assert len(man)==120
 summary=[]
 for m,entry in enumerate(man.itertuples()):
  month=f'{2016+m//12}-{1+m%12:02d}'
  path=root/'ticks/development'/(month+'.parquet')
  assert path==Path(entry.file)
  raw=path.read_bytes();assert hashlib.sha256(raw).hexdigest()==entry.sha256
  tab=pq.read_table(pa.BufferReader(raw),columns=['timestamp','bid','ask'],use_threads=False)
  t,b,a=[tab[k].to_numpy().astype('int64' if k=='timestamp' else 'int32',copy=False) for k in tab.column_names]
  if month=='2021-03':
   z=pd.read_parquet(root/'r3_run/recovered.parquet');assert len(z)==9
   t=np.r_[t,z.time];order=np.argsort(t,kind='stable');t=t[order];b=np.r_[b,z.bid][order];a=np.r_[a,z.ask][order]
  assert (np.diff(t)>=0).all() and (a>=b).all() and b.min()>0
  part=d[(d.signal.dt.year==2016+m//12)&(d.signal.dt.month==1+m%12)]
  ms=part.signal.dt.as_unit('ms').astype('int64').values+1000
  for field,target in [('entry',ms),('exit',ms+part.h.values*60000),('delayed',ms+30000)]:
   idx=t.searchsorted(target,side='right');ix=idx.clip(max=len(t)-1);ok=(idx<len(t))&(t[ix]-target<=60000)
   assert np.array_equal(part[field].notna(),ok) and np.array_equal(t[ix[ok]],part[field].values[ok])
   if field=='entry':start=ix
   if field=='exit':end=ix
   if field!='delayed':
    for quote,col in [(b,'bid' if field=='entry' else 'exitBid'),(a,'ask' if field=='entry' else 'exitAsk')]:
     assert np.allclose(quote[ix[ok]],part[col].values[ok]*1000)
  for row,i,j in zip(part.itertuples(),start,end):
   if row.status!='ok':continue
   mid=(float(b[i])+a[i])/2;long=row.side==1
   net=((b[j]-a[i]) if long else (b[i]-a[j]))*1e4/mid-3
   assert abs(net-row.net)<1e-7
   if row.control:continue
   dt=np.diff(t[i:j+1]);gap=dt.max()/1000
   if gap>120:summary.append((row.id,row.h,gap,np.nan,np.nan,'gap',np.nan));continue
   pnl=((b[i:j+1].astype(float)-a[i]) if long else (b[i]-a[i:j+1].astype(float)))*1e4/mid-3
   hit=np.flatnonzero(abs(pnl)>=20);first='none';seconds=np.nan
   if len(hit):
    h0=hit[0];seconds=(t[i+h0]-t[i])/1000;first='TP' if pnl[h0]>0 else 'SL'
    if np.any(dt==0):
     group=pnl[t[i:j+1]==t[i+h0]]
     if min(group)<=-20 and max(group)>=20:first='tie'
   summary.append((row.id,row.h,gap,pnl.max(),pnl.min(),first,seconds))
  del t,b,a,tab,raw
  if m%12==11:print(month,len(summary),flush=True);guard()
 paths=pd.DataFrame(summary,columns='id h maxGapSec mfe mae first hitSeconds'.split())
 paths.to_parquet(R/'paths.parquet');print(paths['first'].value_counts())
if __name__=='__main__':run()
