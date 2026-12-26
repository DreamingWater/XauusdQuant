import sys
from pathlib import Path
O=Path(__file__).resolve().parent;P=O.parent
sys.path.insert(0,str(P/'v77g'))
from current_guard import guard
import pandas as pd,numpy as np,base64
from PIL import Image,ImageDraw,ImageFont
guard()
def read(k):return pd.read_csv(O/(k+'.csv'))
e=read('events').set_index('id')
u=read('trades')
scores=read('scores').set_index('id')
e=e.join(scores[['long5','long20','L','B','S','asof']])
real=e[(e.kind=='real')&e.fast]
rand=e[(e.kind=='random')&e.fast]
ordinary=e[e.kind=='ordinary']
rng=np.random.default_rng(770)
def ci(t,val):
 w=pd.DataFrame(dict(week=t.D.values//604800000,v=np.asarray(val))).groupby('week').v.agg(['size','sum'])
 i=rng.integers(len(w),size=(2000,len(w)))
 return np.quantile(w['sum'].values[i].sum(1)/w['size'].values[i].sum(1),[.025,.975])
def take(t):
 ids=[];last=0
 for i,d,z in zip(t.index,t.D,t.exit):
  if d>last:ids.append(i);last=z
 return t.loc[ids].copy()
groups={'real':real,'rand':rand,'ordinary':ordinary,'slower':e[(e.kind=='real')&~e.fast]}
r=real[real.ok]
for name,mask in dict(valid=r.ok,brake=r.slow,accel=~r.slow,steep=r['drop']>=.5,soft=r['drop']<.5,slide=r.drop5>=1,clean=r.efficiency>=.5,cheap=r.rate<=.2,combo=r.slow&(r.drop5>=1)&(r.rate<=.2),fall=r['drop']>=.25).items():groups[name]=r[mask]
for col in ['long5','long20','L','B']:
 for k in range(3):groups[col+str(k)]=r[r[col]==k]
for year in [2024,2025]:
 v=r[(r.year==year)&r.long5.notna()&r.L.notna()]
 for name,mask in dict(all=v.ok,up=v.long5==0,pull=(v.long5==0)&(v.L==2),turn=(v.long5!=2)&(v.L==0),down=v.L==2,exhaust=(v.long5!=2)&v.slow).items():groups[name+str(year)]=v[mask]
nav=[];rows=[]
for (n,delay),w in u.groupby(['n','delay']):
 t=e.join(w.set_index('id')).sort_values('D')
 for tag,g in groups.items():
  z=t.loc[t.index.isin(g.index)]
  if not len(z):continue
  a=take(z);a['nav']=100000+a.net.cumsum();a['dd']=a.nav.cummax().clip(lower=100000)-a.nav
  a['tag']=tag
  nav.append(a[['tag','year','D','entry','exit','price','close','fee','gross','net','n','delay','nav','dd']])
  y=a.groupby('year').net.sum()
  rows.append([tag,n,delay,len(z),len(a),a.gross.mean(),a.paid.mean(),a.net.mean(),a.net.sum(),(a.net>0).mean()*100,a.dd.max(),len(y),(y>0).sum(),a[a.year<2025].net.mean(),take(z[z.lag<=5000]).net.mean(),*ci(a,a.net)])
a=pd.concat(nav)
a.to_csv(O/'nav.csv')
a.groupby(['tag','delay','n','year']).net.agg(['size','sum']).to_csv(O/'annual.csv')
s=pd.DataFrame(rows,columns='tag n delay total size gross paid avg net win dd years positive before fresh lo hi'.split())
s.to_csv(O/'summary.csv',index=False)
print(s.query("n==30 and delay==1000")[['tag','size','gross','paid','avg','positive']].round(3).to_string(index=False))
guard()
pairs=[]
def match(label,c,minimum):
 left=real[real.ok&(real['drop']>=minimum)];right=c[c.ok&(c['drop']>=minimum)]
 cols=['atr','spread','drop','drop5']
 X=e[cols].to_numpy().copy();X[:,0]=np.log(X[:,0]);X/=np.array([np.log(1.5),.15,.25,1.])
 buckets=right.groupby(['year','slot']).groups
 for key,g in left.groupby(['year','slot']):
  ids=np.array(buckets.get(key,[]),dtype=int)
  for i in g.sort_values('D').index:
   if not len(ids):break
   dx=np.abs(X[ids]-X[i])
   distance=np.where((dx<=1).all(1)&(np.abs(e.D.values[ids]-e.D.values[i])>86400000),dx.sum(1),np.inf)
   j=distance.argmin()
   if np.isfinite(distance[j]):
    pairs.append([label,i,ids[j]]);ids=np.delete(ids,j)
match('rand',rand,-np.inf)
match('ordinary',ordinary,.25)
z=real.reset_index().merge(rand.reset_index(),on='snap',suffixes=('','R'))
for h in z.itertuples():pairs.append(['same',h.id,h.idR])
p=pd.DataFrame(pairs,columns=['control','left','right'])
p.to_csv(O/'pairs.csv',index=False)
out=[]
for k,g in p.groupby('control'):
 assert g.left.is_unique and g.right.is_unique
 for n,v in u[u.delay==1000].groupby('n'):
  t=e.join(v.set_index('id'))
  l=t.loc[g.left];r=t.loc[g.right];diff=l.net.values-r.net.values
  out.append([k,n,len(g),l.net.mean(),r.net.mean(),diff.mean(),*ci(l,diff),sum(pd.Series(diff).groupby(l.year.values).mean()>0),l['drop'].mean(),r['drop'].mean(),l.spread.mean(),r.spread.mean()])
pd.DataFrame(out,columns='control n size real other delta lo hi positive drop1 drop2 spread1 spread2'.split()).to_csv(O/'compare.csv',index=False)
old=pd.read_csv(P/'v77o/support.csv')
base=a.query("tag=='real' and n==30 and delay==1000")
print(len(base),old.columns,base.groupby('year').net.mean().values-old.net.values)
guard()
