from pathlib import Path
import sys,pandas as pd,numpy as np,pyarrow.parquet as pq,pyarrow as pa,hashlib
R=Path(__file__).resolve().parent;P=R.parent;sys.path.insert(0,str(P/'factor_deep3'))
from guard import guard
guard()
e=pd.read_parquet(P/'v65/events.parquet').query('event in [1,5,7]')
x=pd.read_parquet(P/'bars_checked/train_2016_2025/M5.parquet')
x=x[x.full_minutes&x.in_23h_window&~x.ambiguous_open&~x.ambiguous_close].set_index('available_utc')
assert x.index.max().year==2025
m=pd.DataFrame({k:(x['bid_'+k]+x['ask_'+k])/2 for k in ['open','high','low','close']});m['sp']=(x.ask_close-x.bid_close)*10000/m.close
rows=[];until=e.time.min()
for r in e.itertuples():
 t=r.time;s=r.side;w=r.hi-r.lo;c=r.close;anchor={1:(c+r.prev)/2,5:r.hi,7:r.lo}[r.event];solo=t>=until
 if solo:until=t+pd.Timedelta(minutes=272)
 for mode in 'ICR':
  hit=False;adv=0;status='timeout'
  for k in range(7):
   u=t+pd.Timedelta(minutes=5*k)
   if u not in m.index:status='gap';break
   o,h,l,z,sp=m.loc[u]
   if k:
    if mode=='I':break
    a=l if s==1 else h;adv=max(adv,s*(c-a)/w);hit|=s*(a-anchor)<=.05*w
    if s*(z-anchor)<-.1*w:status='invalid';break
    if s*(z-o)<=0:continue
    if mode=='C' and s*(z-(r.high if s==1 else r.low))<=0:continue
    if mode=='R' and not(hit and s*(z-anchor)>0):continue
   elif mode!='I':continue
   status='order';break
  rows.append([r.id,r.event,mode,t,s,solo,status,u if status=='order' else pd.NaT,anchor,r.width,s*r.score,r.eff,s*(c-r.open)/w,s*(r.position-.5),s*(c-r.prev)/w,s*(r.prev-r.start)/w,m.at[t,'sp'],(r.high-r.low)/w,r.slot,k*5,s*(z-c)/w,adv,sp])
d=pd.DataFrame(rows,columns='id E mode time side solo status order anchor width trend efficiency body position trigger prior spread range slot wait move adverse preSpread'.split())
d.loc[d.status!='order',['wait','move','adverse','preSpread']]=np.nan
d.to_csv(R/'signals.csv',index=False);print(d.groupby(['mode','status']).size())
a=d[d.order.notna()];q=pd.DatetimeIndex(pd.concat([a.order+pd.Timedelta(seconds=31),a.time+pd.Timedelta(seconds=7201)]+[a.order+pd.Timedelta(minutes=h,seconds=1) for h in [0,30,60,120,240]]).unique()).sort_values()
assert q.year.max()==2025
man=pd.read_csv(P/'R1_QA/train_2016_2025.csv');out=[]
for i,r in enumerate(man.itertuples()):
 month=f'{2016+i//12}-{i%12+1:02}';assert i<120
 raw=(P/'ticks/development'/(month+'.parquet')).read_bytes();assert hashlib.sha256(raw).hexdigest()==r.sha256
 tab=pq.read_table(pa.BufferReader(raw),columns=['timestamp','bid','ask'],use_threads=False)
 t,b,a=[tab[k].to_numpy().astype('int64' if k=='timestamp' else 'int32',copy=False) for k in tab.column_names]
 if month=='2021-03':
  z=pd.read_parquet(P/'r3_run/recovered.parquet');t=np.r_[t,z.time];j=t.argsort(kind='stable');t=t[j];b=np.r_[b,z.bid][j];a=np.r_[a,z.ask][j]
 assert (np.diff(t)>=0).all()
 u=q[(q.year==2016+i//12)&(q.month==i%12+1)];ms=u.as_unit('ms').asi8;j=t.searchsorted(ms,'right');ok=(j<len(t))&(t[j.clip(max=len(t)-1)]-ms<=60000);j=j[ok]
 out.append(pd.DataFrame(dict(fill=t[j],bid=b[j]/1000,ask=a[j]/1000),index=u[ok]))
 del raw,tab,t,b,a
 if i%24==23:print(month);guard()
pd.concat(out).to_parquet(R/'quotes.parquet')
