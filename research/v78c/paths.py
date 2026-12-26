from pathlib import Path
import numpy as np,pandas as pd,sys,json
O=Path(__file__).resolve().parent;P=O.parent
sys.path.insert(0,str(P/'v77g'))
from current_guard import guard
guard()
a=pd.read_csv(P/'v78b/audit.csv');z=pd.read_csv(P/'v78b/levels.csv')
focus=pd.read_csv(P/'v78b/focus.csv')
M=60000
def first(x):
 q=np.flatnonzero(x);return q[0] if len(q) else len(x)
def race(x,h):
 i=first(abs(x)>=h)
 return ('pause' if i==len(x) else 'reverse' if x[i]<0 else 'push')
def run():
 paths=[];tr=[];lines={}
 for r in a.itertuples():
  k=r.key;s=r.side;A=r.M5_atr
  with np.load(O/f'{k}.npz') as f:t=f['t'];b=f['b']*.001;h=f['h']*.001
  assert r.year in range(2016,2026) and (np.diff(t)>=0).all() and (b<=h).all()
  m=(b+h)/2;exit=b if s==1 else h;enter=h if s==1 else b
  def ok(end):
   w=t[t<=end]
   return len(w)>0 and end-w[-1]<=5000 and np.diff(np.r_[0,w]).max()<=60000
  valid=ok(90*M)
  lines[k]=[round(float(v),4) for v in m[np.maximum(0,t.searchsorted(np.arange(1,541)*10000,'right')-1)]] if valid else []
  zones=z[z.key==k].copy()
  zones['d']=s*(zones.near-r.mid)/A;zones['far']=zones.d+(zones.hi-zones.lo)/A
  zones=zones[zones.far>=0].sort_values(['d','zone'])
  d=s*(m-r.mid)/A
  for grade,sub in zones.groupby('grade'):
   for q in sub.itertuples():
    inside=q.d<=0
    j=0 if inside else first(d>=q.d)
    touched=valid and j<len(t) and t[j]<=60*M
    row=dict(key=k,year=r.year,side=s,grade=grade,zone=q.zone,tf=q.tf,lo=q.lo,hi=q.hi,inside=inside,dist=q.d,width=q.far-q.d,valid=valid,touch=touched)
    if touched:
     start=0 if inside else t[j];u=t.searchsorted(start+30*M,'right')
     x=d[j:u]-(0 if inside else d[j]);w=d[j:u]
     if not len(x):continue
     forward=first(w>=q.far+.1);back=first(w<=q.d-.1)
     delta=w[-1]-q.far
     row.update(minute=start/M,price=r.mid if inside else m[j],reaction=race(x,.5),small=race(x,.25),large=race(x,1),early=race(x[t[j:u]<=start+10*M],.5),cross=forward<len(w),cross_first=forward<back,back_first=back<forward,hold=delta>=.1,reclaim=forward<len(w) and w[-1]<q.d,netmove=x[-1],isolated=not ((zones.grade.ne(grade))&(zones.d<=q.far)&(zones.far>=q.d)).any())
    paths.append(row)
  for delay,bp,label in [(1000,3,'base'),(3000,5,'stress')]:
   for mode in ['now','wait']:
    start=0
    if mode=='wait':
     if not r.pass2:continue
     C=zones[(zones.grade=='C')&(zones.d<s*(r.AB_target-r.mid)/A)]
     if not len(C):continue
     start=None
     for l in [5,10,15]:
      i=t.searchsorted(l*M)-1
      if i<0 or not ok(l*M):continue
      if np.any(s*(exit[:i+1]-r.wide)<=0) or np.any(s*(exit[:i+1]-r.AB_target)>=0):break
      if d[i]>C.far.max()+.1 and s*(r.AB_target-enter[i])-enter[i]*bp/10000>=2*(s*(enter[i]-r.wide)+enter[i]*bp/10000):
       start=l*M;break
     if start is None:continue
    j=t.searchsorted(start+delay)
    if j>=len(t) or not ok(start+60*M) or t[j]>start+delay+5000:continue
    E=enter[j];cost=E*bp/10000
    if mode=='wait' and s*(exit[j]-r.wide)<=0:continue
    y=s*(exit[j:t.searchsorted(start+60*M,'right')]-E)
    if not len(y):continue
    i=first((y<=s*(r.wide-E))|(y>=s*(r.AB_target-E))) if r.pass2 else len(y)
    tr.append(dict(key=k,year=r.year,mode=mode,scenario=label,start=start/M,entry=E,net60=y[-1]-cost,net30=y[t.searchsorted(start+30*M,'right')-j-1]-cost,bracket=(y[min(i,len(y)-1)]-cost if r.pass2 else np.nan),result=('timeout' if i==len(y) else 'stop' if y[i]<=s*(r.wide-E) else 'target'),fee=cost))
 p=pd.DataFrame(paths);p['rank_dist']=np.where(p.inside,p.width+p.dist,p.dist);p=p.sort_values(['key','grade','rank_dist']);p['primary']=~p.duplicated(['key','grade','inside'])
 p.to_csv(O/'paths.csv',index=False)
 pd.DataFrame(tr).to_csv(O/'trades.csv',index=False)
 (O/'lines.json').write_text(json.dumps(lines))
 guard()
if __name__=='__main__':run()
