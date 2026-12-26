from engine import *
def inputs():
 src=P/'v77c/night/panel.csv'
 assert hashlib.sha256(src.read_bytes()).hexdigest()=='3a88d68217da56e0130ae3b64a8cec06761d891809bb0972d7a2efd614e58756'
 d=pd.read_csv(src,parse_dates=['time']).query('h==60').sort_values('decision').copy()
 assert d.uid.is_unique and len(d)==2734 and d.year.between(2016,2025).all()
 f=pd.read_parquet(P/'v77d0/exact/M15.parquet')
 assert f.index.year.max()==2025
 tr=pd.concat([f.high-f.low,(f.high-f.close.shift()).abs(),(f.low-f.close.shift()).abs()],axis=1).max(axis=1)
 d['A']=tr.rolling(14).mean().loc[d.time].values
 assert d.A.gt(0).all()
 d['day']=d.time.dt.strftime('%Y-%m-%d')
 return d
def quotes(m,ref):
 path=P/'ticks/development'/(m+'.parquet')
 assert path==Path(ref.file)
 raw=path.read_bytes();assert hashlib.sha256(raw).hexdigest()==ref.sha256
 tab=pq.read_table(pa.BufferReader(raw),columns=['timestamp','bid','ask'],use_threads=False)
 t,b,a=[tab[k].to_numpy().astype('int64' if k=='timestamp' else 'int32',copy=False) for k in tab.column_names]
 if m=='2021-03':
  z=pd.read_parquet(P/'r3_run/recovered.parquet');assert len(z)==9
  t=np.r_[t,z.time];ix=np.argsort(t,kind='stable');t=t[ix];b=np.r_[b,z.bid][ix];a=np.r_[a,z.ask][ix]
 assert (np.diff(t)>=0).all() and (a>=b).all() and b.min()>0
 return t,b,a
def run():
 guard();lock=open(R/'account.lock','a+b');msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
 d=inputs()
 d[['uid','day','time','decision','side','A','gap','stale']].to_csv(R/'signals.csv',index=False)
 man=pd.read_csv(P/'R1_QA/train_2016_2025.csv');assert len(man)==120
 state={(sc,mode):(CASH,CASH) for sc in SC for mode in range(7)}
 for i,ref in enumerate(man.itertuples()):
  month=f'{2016+i//12}-{i%12+1:02}'
  dst=R/(month+'-curve.csv')
  if dst.exists():
   for r in pd.read_csv(dst,float_precision='round_trip').itertuples():state[r.sc,r.mode]=r.balance,r.peak
   continue
  t,b,a=quotes(month,ref)
  data=d[d.day.str.startswith(month)]
  logs=[];curve=[]
  for day,g in data.groupby('day'):
   block=(g.decision.diff().fillna(1e10)>3725000).cumsum()
   for _,h in g.groupby(block):
    assert len(h)<=2
    for sc,(delay,bp) in SC.items():
     for mode in range(7):
      events=[]
      for r in h.itertuples():
       x=orders(t,b,a,int(r.decision),int(r.side),r.A,delay,bp,mode)
       events.append(np.column_stack([x,np.full(len(x),r.side),np.full(len(x),r.uid)]))
      ev=np.vstack(events)
      ev=ev[np.argsort(ev[:,0],kind='stable')]
      assert ev[:,10].max()<=CAP+1e-6
      prev,hi=state[sc,mode]
      vals=mark(t,b,a,ev,prev,hi)
      state[sc,mode]=vals[:2]
      curve.append([day,sc,mode,int(h.uid.iloc[0]),len(h),prev,*vals])
      for e in ev:
       ix=int(e[0]);logs.append([day,sc,mode,int(h.uid.iloc[0]),t[ix],b[ix],a[ix],*e])
  for name,rows,cols in [('orders',logs,'day sc mode block ms bid ask idx request qty fill fee reason ref left avg cash planned risk side uid'),('curve',curve,'day sc mode block n start balance peak dd ddcash floating margin free minNav maxNav ozHours ddTime floatTime peakTime minTime maxTime')]:
   path=R/f'{month}-{name}.csv'
   temp=path.with_suffix('.part');pd.DataFrame(rows,columns=cols.split()).to_csv(temp,index=False);temp.replace(path)
  del t,b,a
  if i%12==11:guard();print(month,state['main',0],flush=True)
 print('DONE')
if __name__=='__main__':run()
