from pathlib import Path
import sys
O=Path(__file__).resolve().parent
sys.path.insert(0,str(O.parent/'v77d12'))
from replay import *
guard()
d=inputs()
old=pd.read_csv(P/'v77e/accounts.csv').query("kind==3 and group=='all'")
snap=pd.read_csv(P/'v76/states.csv',parse_dates=['time'],low_memory=False).query("stable and time.dt.minute==0").set_index('time')
v=pd.read_csv(P/'v77/out.csv',parse_dates=['time'],low_memory=False)
v=v[v.method=='V3'].copy()
v['uid']=v.index
v=v.set_index(['time','side'])
f=pd.read_parquet(P/'v77d0/exact/M15.parquet')
assert f.index.year.max()==2025 and snap.index.year.max()==2025
atr=pd.concat([f.high-f.low,(f.high-f.close.shift()).abs(),(f.low-f.close.shift()).abs()],axis=1).max(axis=1).rolling(14).mean()
snap['A']=atr.reindex(snap.index)
man=pd.read_csv(P/'R1_QA/train_2016_2025.csv')
assert len(man)==120 and snap.A.notna().all()
for i,ref in enumerate(man.itertuples()):
 month=f'{2016+i//12}-{i%12+1:02}';dst=O/(month+'.csv')
 if dst.exists():continue
 guard();t,b,a=quotes(month,ref);rows=[]
 for time,r in snap[snap.index.strftime('%Y-%m')==month].iterrows():
  ms=time.value//1000000+1000
  j,k=t.searchsorted([ms,ms+3600000],'right')
  mid=(b[j:k]+a[j:k])/2000
  for s in [1,-1]:
   edge=r.bottom if s==1 else r.top
   has=(time,s) in v.index
   if has:vr=v.loc[(time,s)]
   for method in (['box','V3'] if has else ['box']):
    level=vr.level if method=='V3' else edge
    scale=vr.atr if has else r.A
    if not .3<(r.close-level)*s/scale<=6 and method=='box':continue
    near=abs(level-edge)<=.25*(r.top-r.bottom)
    ids=np.flatnonzero((mid-level)*s<=.2*scale)
    if not len(ids):continue
    h=j+ids[0];T=t[h]
    for wait in [0,5,10,15]:
     D=T+wait*60000;end=t.searchsorted(D,'right')
     z=((a[h:end]+b[h:end])/2000-level)*s/r.A
     ok=D-t[end-1]<=5000 and np.diff(t[h:end]).max(initial=0)<=120000
     confirm=z[-1]>=.1 and z[-1]-z.min()>=.2
     if t[-1]<=D+36003000:pass
     if t[-1]<=D+3603000:continue
     for sc,(delay,bp) in SC.items():
      e=orders(t,b,a,D,s,r.A,delay,bp,6)
      assert len(e)==2
      size=e[0,2];net=e[:,9].sum()
      ev=np.column_stack([e,[s,s],[0,0]])
      ev[:,2]/=size;ev[:,4]/=size;ev[:,9]/=size
      m=mark(t,b,a,ev,1e5,1e5)
      ix=e[:,0].astype(int)
      assert abs(m[0]-1e5-net/size)<1e-6
      rows.append([str(time),time.hour,time.year,s,method,int(vr.uid) if has else -1,level,edge,near,T,wait,D,ok,confirm,sc,t[ix[0]],t[ix[1]],*e[:,3],size,net,net/size,e[:,4].sum()/size,((a[ix]-b[ix])/2000).sum(),m[3],m[4],m[7]-1e5,m[8]-1e5])
 pd.DataFrame(rows,columns='time hour year side method uid level edge near touch wait D ok confirm sc entry exit price close oz original net fee spread dd floating low high'.split()).to_csv(dst,index=False)
 del t,b,a
 if i%12==11:print(month,flush=True)
