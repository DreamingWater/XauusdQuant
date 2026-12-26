from pathlib import Path
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np,pandas as pd,os
R=Path(__file__).resolve().parent
d=pd.read_csv(R/'signals.csv',parse_dates=['time','order']);q=pd.read_parquet(R/'quotes.parquet');assert q.index.is_unique
def quote(t):return q.reindex(t).reset_index(drop=True)
a=quote(d.order+pd.Timedelta(seconds=1));l=quote(d.order+pd.Timedelta(seconds=31))
def cash(a,b):
 return np.where(d.side==1,b.bid-a.ask,a.bid-b.ask)*20000/(a.bid+a.ask)
d['entry']=a['fill'];d['year']=d.time.dt.year;d['month']=(d.year-2016)*12+d.time.dt.month-1
for h in [30,60,120,240,0]:
 b=quote((d.order if h else d.time.where(d.order.notna()))+pd.Timedelta(minutes=h or 120,seconds=1))
 d['net'+str(h)]=cash(a,b)-3
 if h==120:
  d['exit']=b['fill'];d['delay']=cash(l,b)-3;d['spreadCost']=((b.ask-b.bid)+(a.ask-a.bid))*10000/(a.ask+a.bid)
d['opp']=d.net120.where(d.order.notna(),0)
d['immediate']=d.id.map(d[d['mode']=='I'].set_index('id').net120)
d['gain']=d.opp-d.immediate;d['same']=d.net0-d.immediate
old=pd.read_parquet(R.parent/'v65/outcomes.parquet')
for h in [30,60,120,240]:
 g=d[d['mode']=='I'];assert np.allclose(g['net'+str(h)],old[old.h==h].set_index('id').net.loc[g.id],equal_nan=True)
d.to_csv(R/'results.csv',index=False)
rng=np.random.default_rng(661)
def weights(n):
 u=rng.integers(n,size=(20000,n//3));w=np.zeros((20000,n))
 for k in range(3):np.add.at(w,(np.arange(len(u))[:,None],(u+k)%n),1)
 return w
W=weights(120);B=weights(60)
def low(g,key,count):
 a=g.dropna(subset=[key]);r=W@np.bincount(a.month,weights=a[key],minlength=120);n=W@np.bincount(a.month,minlength=120)
 return np.quantile(r/np.maximum(n,1),.025/count)
def auc(x,y):
 z=x[y];u=x[~y];return ((z[:,None]>u).mean()+.5*(z[:,None]==u).mean())
rows=[];features=[];boots=[]
for (e,m),g in d.groupby(['E','mode']):
 t=g.dropna(subset=['net120']);v=t.net120;annual=t.groupby('year').net120.mean()
 early=t[t.year<=2020];late=t[t.year>2020]
 rows.append([e,m,len(g),g.order.count(),len(t),*g[['net30','net60','net120','net240']].mean(),v.mean()+3,v.mean()-3,t.delay.mean(),(v>0).mean(),early.net120.mean(),late.net120.mean(),sum(annual>0),g.opp.mean(),g.gain.mean(),t.immediate.mean(),g.net0.mean(),g.same.mean(),t[t.solo].net120.mean(),low(t,'net120',9),low(g,'gain',6),t.wait.mean(),t.spreadCost.mean()])
 for key in list(d.columns[9:23]):
  x=early[key].values;y=early.net120.values>0;u=late[key].values;v=late.net120.values>0
  if min(len(x),len(u))<60 or min(y.sum(),(~y).sum(),v.sum(),(~v).sum())<15 or np.ptp(x)==0 or np.ptp(u)==0:continue
  sign=1 if auc(x,y)>=.5 else -1;x=x*sign;u=u*sign;cut=np.median(x);fav=u>=cut
  ys=[auc(z[key].values*sign,z.net120.values>0) for _,z in late.groupby('year') if z.net120.min()<=0<z.net120.max()]
  pos=u[v];neg=u[~v];month=late.month.values-60
  mat=np.zeros((60,60));np.add.at(mat,(month[v,None],month[~v]),(pos[:,None]>neg)*1.+.5*(pos[:,None]==neg))
  den=(B@np.bincount(month[v],minlength=60))*(B@np.bincount(month[~v],minlength=60))
  boot=np.einsum('ij,ij->i',B@mat,B)/np.maximum(den,1);boots.append(boot)
  features.append([e,m,key,sign,cut*sign,auc(x,y),auc(u,v),sum(np.array(ys)>.5),sum(fav),late.net120[fav].mean(),late.net120[~fav].mean()])
s=pd.DataFrame(rows,columns='E mode N orders fills m30 m60 m120 m240 only stress delay win early late years opp gain matched sameExit timing solo low gainLow wait spread'.split())
s['pass']=(s.fills>=150)&(s.fills>=.98*s.orders)&(s.years>=7)&(s[['early','late','delay','stress','low']].min(axis=1)>0)
s.to_csv(R/'scores.csv',index=False)
f=pd.DataFrame(features,columns='E mode feature sign threshold train auc years n good bad'.split());f['low']=np.quantile(boots,.025/len(f),axis=1);f['pass']=(f.auc>=.55)&(f.years>=4)&(f.good>f.bad)&(f.low>.5)
f.sort_values('auc',ascending=False).to_csv(R/'features.csv',index=False)
d.groupby(['E','mode','year']).net120.agg(['count','mean']).to_csv(R/'annual.csv')
print(s.round(2).to_string(index=False));print(len(f),f['pass'].sum(),f.nlargest(5,'auc').round(3).to_string(index=False))
