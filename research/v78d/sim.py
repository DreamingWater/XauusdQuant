from pathlib import Path
import sys,pandas as pd,numpy as np,json
O=Path(__file__).resolve().parent;P=O.parent
sys.path.insert(0,str(P/'v77g'))
from current_guard import guard
guard()
a=pd.read_csv(P/'v78a2/confirmations.csv',float_precision='round_trip').sort_values('D')
a['utc']=pd.to_datetime(a.D,unit='ms');a['year']=a.utc.dt.year
assert len(a)==a.key.nunique()==2279 and a.year.between(2016,2025).all()
B=pd.read_csv(P/'v78b/audit.csv')
a['focus']=a.key.isin(B[B.pass2].key)
a['wide']=a.side*np.minimum(a.side*a.invalid_ref,a.side*a.edge-.1*a.width-a.spread/2)
a['risk']=a.side*(a.entry_ref-a.wide)
a['rangeATR']=a.width/a.M5_atr
a['bodyATR']=a.side*(a.close-a.open)/a.M5_atr
a['aheadATR']=a.side*(a.mid-a.edge)/a.M5_atr
a['costATR']=(a.spread+a.mid*.0003)/a.M5_atr
a['riskATR']=a.risk/a.M5_atr
a['volBP']=a.M5_atr/a.mid*10000
a['trend']=a.side
a['prior']=a.geometry
assert (a.risk>0).all() and (a.extreme_ms<a.D).all()
M=60000
def calc():
 rows=[];bad=[];charts={}
 for r in a.itertuples():
  with np.load(O/f'{r.key}.npz') as p:t=p['t'];b=p['b']*.001;h=p['h']*.001
  assert (np.diff(t)>=0).all() and (b<=h).all()
  s=r.side;A=r.M5_atr;ex=b if s==1 else h;en=h if s==1 else b
  for typ,delay,bp in [('base',1000,3),('stress',3000,5)]:
   j=t.searchsorted(delay)
   for H in [15,30,60,120]:
    end=H*M;l=t.searchsorted(end,'right');u=t.searchsorted(end+delay)
    reason='ok'
    if not r.quality:reason='quality'
    elif j>=len(t) or t[j]>delay+5000:reason='entry'
    elif u>=len(t) or t[u]>end+delay+5000 or int(t[u])+r.D>=1767225600000:reason='end'
    elif np.diff(np.r_[0,t[:u+1]]).max()>60000:reason='gap'
    elif not (A>0 and r.M5_ms<=r.D):reason='atr'
    bad.append((r.key,typ,H,reason))
    if reason!='ok':continue
    E=en[j];c=E*bp/10000;R=r.risk+c
    y=s*(ex[j:l]-E)-c
    hi=np.maximum.accumulate(y);stop=s*(r.wide-E)-c
    base=dict(key=r.key,scenario=typ,H=H,entry=E,cost=c,R=R,mfe=y.max(),mae=-y.min(),favtime=t[j+y.argmax()]/M,advtime=t[j+y.argmin()]/M)
    if typ=='base':charts[r.key]=[H,(s*(ex[t.searchsorted(np.arange(1,H*6+1)*10000,'right')-1]-E)-c).round(4).tolist()]
    for mode,sig in [('time',None),('stop',y<=stop),('atr',(y<=stop)|(y>=A)),('oneR',(y<=stop)|(y>=R)),('trail',(y<=stop)|((hi>=A)&(y<=hi-.75*A))),('protect',(y<=stop)|((hi>=.5*R)&(y<=0))|(y>=R)),('level',None)]:
     if mode=='level':
      if not r.geometry:continue
      sig=(y<=stop)|(s*(ex[j:l]-r.target_ref)>=0)
     ix=np.flatnonzero(sig) if sig is not None else []
     n=j+ix[0] if len(ix) else l
     trigger=t[n] if n<l else end
     out=t.searchsorted(trigger+delay)
     assert j<=out<=u
     net=s*(ex[out]-E)-c
     rows.append(dict(**base,mode=mode,signal=trigger/M,exitms=int(t[out]),exit=ex[out],lag=int(t[out]-trigger),pnl=net,multiple=net/R,result='time' if n==l else 'stop' if y[n-j]<=stop else 'rule'))
 pd.DataFrame(rows).to_csv(O/'runs.csv',index=False,float_format='%.10g')
 pd.DataFrame(bad,columns=['key','scenario','H','reason']).to_csv(O/'quality.csv',index=False)
 a.to_csv(O/'events.csv',index=False)
 (O/'series.json').write_text(json.dumps({int(k):v for k,v in charts.items()}))
 guard()
if __name__=='__main__':calc()
