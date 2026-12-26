from replay import *
@njit
def audit_tick(t,b,a,e,bal,top):
 # Reconstruct each sub-position independently from the direction and executed quantity.
 live=np.zeros((2,4));loss=0.;raw=0.;floor=bal;high=bal;dd=0.;cashdd=0.;minfree=bal;mg=0.;maxunits=0.;avgExposure=0.
 firstID=e[0,13]
 localDD=0.;localCashDD=0.;localDD100=0.;firstFail=0;lowT=0;highT=0
 for k in range(len(e)):
  i=int(e[k,0]);q=e[k,2];pr=e[k,3];commission=e[k,4]
  h=0 if e[k,13]==firstID else 1
  u=live[h,0];avg=live[h,1];s=e[k,12]
  if q>0:
   live[h,1]=(avg*u+pr*q)/(u+q)
   live[h,2]=s
  else:bal+=(-q)*s*(pr-avg)
  bal-=commission
  live[h,3]=commission/abs(q)
  live[h,0]+=q
  assert live[h,0]>=0 and live[h,0]==e[k,7]
  assert abs(live[h,1]-e[k,8])<1e-7
  last=int(e[k+1,0]) if k+1<len(e) else i
  units=live[0,0]+live[1,0]
  maxunits=max(maxunits,units)
  avgExposure+=units*(t[last]-t[i])/3600000
  for j in range(i,last+1):
   pnl=0.;closeCost=0.
   for n in range(2):
    px=(b[j] if live[n,2]>0 else a[j])/1000.
    pnl+=live[n,0]*live[n,2]*(px-live[n,1])
    closeCost+=live[n,0]*live[n,3]
   raw=max(raw,-pnl);loss=max(loss,closeCost-pnl)
   nav=bal+pnl-closeCost
   required=units*(b[j]+a[j])/40000
   mg=max(mg,required);minfree=min(minfree,nav-required)
   if nav>high:highT=t[j]
   if nav<floor:lowT=t[j]
   high=max(high,nav);floor=min(floor,nav)
   localDD=max(localDD,1-nav/high);localCashDD=max(localCashDD,high-nav)
   if high>100000:localDD100=max(localDD100,(high-nav)/(high-100000))
   if nav-required<100000 and firstFail==0:firstFail=t[j]
   top=max(top,nav);dd=max(dd,1-nav/top);cashdd=max(cashdd,top-nav)
 assert live[:,0].sum()==0
 return bal,top,dd,cashdd,loss,mg,minfree,floor,high,avgExposure,raw,maxunits,localDD,localCashDD,localDD100,firstFail,lowT,highT
def verify(folder,capital):
 guard()
 lock=open(R/'account.lock','a+b');msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
 sig=inputs().set_index('uid')
 man=pd.read_csv(P/'R1_QA/train_2016_2025.csv')
 state={(sc,k):(capital,capital,0) for sc in SC for k in range(7)}
 rec=[];sub=[]
 old=P/'v77c/night/frozen.csv'
 assert hashlib.sha256(old.read_bytes()).hexdigest()=='52d8756d9eadc01dcdede1fa807939eed659dfe8ea6d523a1791a0c6b06ddeee'
 keep=set(pd.read_csv(old).query("model=='gb' and variant=='joint' and h==60 and selected").uid)
 assert len(keep)==134
 subset={k:(100000.,100000.,0) for k in range(7)}
 for i,ref in enumerate(man.itertuples()):
  m=f'{2016+i//12}-{1+i%12:02}'
  t,b,a=quotes(m,ref)
  logs=pd.read_csv(folder/f'{m}-orders.csv',float_precision='round_trip')
  curves=pd.read_csv(folder/f'{m}-curve.csv',float_precision='round_trip')
  if len(logs)==0:
   assert not sig.day.str.startswith(m).any()
   continue
  for sc,(delay,fee) in SC.items():
   l=logs[logs.sc==sc]
   idx=l.idx.astype(int).values
   assert np.array_equal(t[idx],l.ms) and np.array_equal(a[idx],l.ask) and np.array_equal(b[idx],l.bid)
   assert np.all(t.searchsorted(l.request.values+delay,'right')==idx)
   ex=np.where(l.side*l.qty>0,a[idx],b[idx])/1000
   assert np.allclose(ex,l.fill,rtol=0,atol=1e-9)
   dec=sig.loc[l.uid,'decision'].values
   h=t.searchsorted(dec,'right')-1
   assert np.allclose(l.fee,abs(l.qty)*(a[h]+b[h])/2000*fee/20000)
   assert l.planned.max()<=100+1e-8 and (l.ms>dec).all()
   assert l[l.reason==1].groupby('mode').size().eq(sig.day.str.startswith(m).sum()).all()
  cols='idx request qty fill fee reason ref left avg cash planned risk side uid'.split()
  e=logs[cols].values
  bounds=np.r_[0,np.flatnonzero((logs[['mode','sc','block']].values[1:]!=logs[['mode','sc','block']].values[:-1]).any(1))+1,len(e)]
  assert len(bounds)==len(curves)+1
  for j,r in enumerate(curves.itertuples()):
   u=e[bounds[j]:bounds[j+1]]
   bal,peak,last=state[r.sc,r.mode]
   assert abs(bal-r.start)<1e-6 and last<t[int(u[0,0])]
   vals=audit_tick(t,b,a,u,bal,peak)
   expected=[r.balance,r.peak,r.dd,r.ddcash,r.floating,r.margin,r.free,r.minNav,r.maxNav,r.ozHours]
   assert np.allclose(vals[:10],expected,rtol=1e-9,atol=1e-6),(m,r,vals)
   state[r.sc,r.mode]=vals[0],vals[1],t[int(u[-1,0])]
   if r.sc=='main':
    for id0 in np.unique(u[:,13]):
     if id0 in keep:
      cut=u[u[:,13]==id0]
      bal0,pk0,last0=subset[r.mode]
      assert t[int(cut[0,0])]>last0
      v0=audit_tick(t,b,a,cut,bal0,pk0)
      subset[r.mode]=(v0[0],v0[1],t[int(cut[-1,0])])
      sub.append([r.day,id0,r.mode,*v0[:12]])
   rec.append((r.block,r.sc,r.mode,*vals[10:]))
  del a,b,t
  if i%12==11:guard();print(m,flush=True)
 pd.DataFrame(rec,columns='block sc mode grossFloat peakUnits localDD localCashDD localDD100 firstFail lowT highT'.split()).to_csv(R/'verified.csv',index=False,mode='x')
 assert len(sub)==134*7
 pd.DataFrame(sub,columns='day uid mode balance peak dd ddcash floating margin free minNav maxNav ozHours grossFloat peakUnits'.split()).to_csv(R/'subset.csv',index=False,mode='x')
 print('OK',len(rec))
if __name__=='__main__':
 folder=R/'extended' if (R/'extended').exists() else R
 verify(folder,200000. if folder!=R else CASH)

