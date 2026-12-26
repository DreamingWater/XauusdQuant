import sys,pathlib
O=pathlib.Path(__file__).resolve().parent
sys.path.insert(0,str(O.parent/'v77d12'))
from replay import *
guard()
d=inputs()
levels=pd.read_csv(P/'v77/out.csv',usecols=['time','level','side','method'],parse_dates=['time']).loc[d.uid]
assert (levels.time.values==d.time.values).all() and (levels.side.values==d.side.values).all()
d['level']=levels.level.values
s=pd.read_csv(P/'v76/states.csv',usecols='time stable top bottom L B'.split(),parse_dates=['time'])
d=d.drop(columns=['h']).merge(s,on='time',validate='m:1')
assert len(d)==2734
man=pd.read_csv(P/'R1_QA/train_2016_2025.csv')
assert len(man)==120
for i,ref in enumerate(man.itertuples()):
 month=f'{2016+i//12}-{i%12+1:02}'
 dst=O/(month+'.csv')
 if dst.exists():continue
 guard()
 t,b,a=quotes(month,ref)
 rows=[]
 for r in d[d.day.str.startswith(month)].itertuples():
  T=int(r.decision)-60000;D=T+900000
  k,j=t.searchsorted([T,D],side='right')
  z=((b[k-1:j]+a[k-1:j])/2000-r.level)*r.side/r.A
  assert t[k-1]==T
  low=z.argmin(); end=z[-1]
  fade=z[low]<=.1 and end>=.15 and end-z[low]>=.35 and z[-1]>z[t.searchsorted(D-300000,'right')-k] and low<len(z)-1
  step=0
  for x in z:
   if step==0 and x<=-.35:step=1
   elif step==1 and x>=-.10:step=2
  br=step==2 and end<=-.25
  edge=r.bottom if r.side==1 else r.top
  box=r.stable and abs(r.level-edge)<=.25*(r.top-r.bottom) and end>=.1 and end-z[low]>=.2
  ok=D-t[j-1]<=5000 and np.diff(t[k-1:j]).max(initial=0)<=120000
  for sc,(delay,bp) in SC.items():
   for direction in [1,-1]:
    side=direction*r.side
    e=orders(t,b,a,D,side,r.A,delay,bp,6)
    assert len(e)==2 and e[0,2]==-e[1,2]
    v=mark(t,b,a,np.column_stack([e,[side,side],[r.uid,r.uid]]),100000.,100000.)
    ix=e[:,0].astype(int)
    assert abs(v[0]-1e5-side*e[0,2]*(e[1,3]-e[0,3])+sum(e[:,4]))<1e-6
    rows.append([r.uid,r.day,T,D,r.level,r.A,r.side,r.M5+r.M15+r.H1+r.H4,r.L,r.B,ok,fade,br,box,sc,direction,t[ix[0]],t[ix[1]],e[0,2],e[0,3],e[1,3],e[1,5],sum(e[:,4]),sum((a[ix]-b[ix])/2000)*e[0,2],v[0]-1e5,v[3],v[4],v[5],v[7]-1e5,v[8]-1e5])
 pd.DataFrame(rows,columns='uid day touch decision level atr side periods L B ok fade br box sc direction entry exit oz buy sell reason fee spread net localDD floating margin low high'.split()).to_csv(dst,index=False)
 del t,b,a
 if i%12==11:print(month,flush=True)

