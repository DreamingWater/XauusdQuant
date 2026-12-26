from pathlib import Path
import numpy as np,pandas as pd
R=Path(__file__).resolve().parent;P=R.parent
v=pd.read_csv(R/'visual.csv');d=pd.read_csv(R/'states.csv',low_memory=False,parse_dates=['time'])
rows=[]
for (n,w),t in v.groupby(['model','win']):
 if w=='relation':continue
 b=t[t.pred==1]
 for pct in [100,50,20]:
  q=b.nlargest(int(np.ceil(len(b)*pct/100)),'conf')
  rows.append([n,w,pct,len(q),q.conf.mean(),sum(q.y==1),(q.y==1).mean(),sum(q.y==1)/max(1,sum(t.y==1))])
f=pd.DataFrame(rows,columns='model win keep n score correct precision recall'.split());f.to_csv(R/'range.csv',index=False)
print(f[f.model.isin(['59L0','59B0','59L1','59B1'])].round(3).to_string(index=False))
rows=[]
for k in ['L','B']:
 t=v[v.model==('59'+k+'0')];t=t.copy();t['second']=v.loc[v.model==('59'+k+'1'),'y'].values
 for state in [0,1,2]:
  b=t[t.pred==state]
  for frac in [0,.5,.8,.9]:
   cut=d.loc[(d.year==2024)&(d[k]==state),k+'p'].quantile(frac) if frac else 0
   h=b[b.conf>=cut]
   rows.append([k,state,frac,cut,len(h),h.conf.mean(),(h.y==state).mean(),(h.second==state).mean(),((h.y==state)&(h.second==state)).mean(),(h.y!=h.second).mean()])
f=pd.DataFrame(rows,columns='model state quantile cutoff n score first second joint disagree'.split());f.to_csv(R/'fixed.csv',index=False);print(f[f.state==1].round(3).to_string(index=False))
rng=np.random.default_rng(76);rows=[]
def comparison(u,l,h,label,match=1):
 a=u[l];b=u[h]
 for m in [15,30,60,120]:
  vals=[]
  for t in [a,b]:
   f=t[t['y'+str(m)]>=0];weeks=((f.time-pd.Timestamp('2025-01-01',tz='UTC')).dt.days//7).values
   vals.append((np.bincount(weeks,weights=(f['y'+str(m)]==match).astype(float),minlength=53),np.bincount(weeks,minlength=53)))
  w=rng.multinomial(53,[1/53]*53,10000)
  x=[(w@n)/np.maximum(1,w@tot) for n,tot in vals]
  rows.append([label,m,*[int(a[1].sum()) for a in vals],*[n.sum()/tot.sum() for n,tot in vals],*np.quantile(x[1]-x[0],[.025,.975])])
u=d[(d.year==2025)&(d.local>=0)&(d.prior>=0)]
for k in ['L','B']:
 for j in [0,1,2]:comparison(u,u[k]==j,(u[k]==j)&(u[k+'top']==True),k+str(j),j)
comparison(u,u.both,u.both&(u.Ltop==True)&(u.Btop==True),'both')
comparison(u,u.local==1,u.stable,'stable')
pd.DataFrame(rows,columns='key horizon n retained allRate topRate lo hi'.split()).to_csv(R/'lift.csv',index=False)
g=pd.read_parquet(P/'r7_run/grid.parquet');assert g.index.max().year==2025
t=d[d.stable&(d.edge!=0)].copy();G=[]
for j in range(0,125,5):
 q=g.reindex(t.time+pd.Timedelta(minutes=j,seconds=1))
 G.append(np.where(t.edge>0,q.ask if j==0 else q.bid,q.bid if j==0 else q.ask)/1000)
price=np.array(G).T;side=t.edge.values;mid=(t.top+t.bottom).values/2;w=(t.top-t.bottom).values
ok=np.isfinite(price).all(1);t=t[ok].copy();price=price[ok];side=side[ok];mid=mid[ok];w=w[ok]
t['usable']=(mid-price[:,0])*side>0
for j in [3,6,12,24]:
 v=(price[:,1:j+1]-mid[:,None])*side[:,None]
 target=v>=0;stop=v<=-.6*w[:,None]
 Hit=(target|stop).any(1);idx=np.where(Hit,(target|stop).argmax(1)+1,j)
 t['first'+str(j*5)]=np.where(Hit,np.where(target[np.arange(len(t)),idx-1],1,-1),0)
 t['net'+str(j*5)]=(price[np.arange(len(t)),idx]-price[:,0])*side*1e4/price[:,0]-3
t.to_csv(R/'edges.csv',index=False)
print(t.usable.sum(),t[t.usable].filter(regex='net').mean())

