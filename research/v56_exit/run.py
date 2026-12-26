from pathlib import Path
import pandas as pd,numpy as np
R=Path(__file__).resolve().parent
x=pd.read_parquet(R.parent/'bars_checked/train_2016_2025/M1.parquet',columns=['available_utc','bid_high','bid_low','bid_close','ask_close','full_minutes','in_23h_window','ambiguous_close'])
t=pd.DatetimeIndex(x.available_utc)
assert t.is_monotonic_increasing and t.is_unique and t.year.max()<=2025 and (t==x.index+pd.Timedelta(minutes=1)).all()
p=(x.bid_close.values+x.ask_close.values)/2
hi=x.bid_high.values;lo=x.bid_low.values
bad=np.cumsum((~x.full_minutes|~x.in_23h_window|x.ambiguous_close|~np.isfinite(p+hi+lo)).values)
i=np.flatnonzero(t.minute%10==0);i=i[i>=31]
i=i[(t[i]-t[i-30]==pd.Timedelta(minutes=30))&(bad[i]==bad[i-31])]
T=t[i];g=pd.DataFrame(index=T)
for n in (10,30):
 j=i[:,None]-np.arange(n)
 a=hi[j].max(1);b=lo[j].min(1)
 g[str(n)]=a-b
 if n==30:g['pos']=(x.bid_close.values[i]-b)/np.maximum(a-b,1e-8)
# trailing 120 same UTC hour blocks, no current block
for n in ['10','30']:
 g['m'+n]=g.groupby((T-pd.Timedelta(minutes=1)).hour)[n].transform(lambda s:s.shift().rolling(120,min_periods=90).median())
g['q']=g['30']/g.m30
g['recent']=g['10']/g.m10
def bb(d):
 a=p[i[:,None]-d-np.arange(20)]
 return a.std(1)/a.mean(1)
g['bb']=bb(0)/np.maximum(bb(5),1e-10)
g['narrow']=g.q<.7
start=g.narrow&(g.q.shift()>=.7)&(T-T.to_series().shift()==pd.Timedelta(minutes=10))
j=np.flatnonzero(start)
# apply cooldown before inspecting outcomes
keep=[]
for u in j:
 if not keep or T[u]-T[keep[-1]]>=pd.Timedelta(minutes=60):keep.append(u)
j=np.array(keep);print(len(start[start]),len(j))
j=j[j+6<len(T)]
j=j[(T[j+6]-T[j]==pd.Timedelta(minutes=60))&(T[j+6].year==T[j].year)]
# use only pre-anchor observations in future reference medians
rat=[];paths=[]
for h in range(1,7):
 end=i[j+h]
 hour=((T-pd.Timedelta(minutes=1)).hour)
 med=g.groupby(hour)['10'].transform(lambda s:s.shift(6).rolling(120,min_periods=90).median())
 rat.append((g['10']/med).values[j+h])
 a=p[end[:,None]-np.arange(10,-1,-1)]
 d=a[:,-1]-a[:,0];z=d/np.maximum(np.linalg.norm(np.diff(a),axis=1),1e-9);r=abs(d)/np.maximum(np.ptp(a,axis=1),1e-9)
 paths.append(np.select([(z>=1.15)&(r>=.65),(z<=-1.15)&(r>=.65),(abs(z)<=.65)&(r<=.45)],['U','D','R'],'?'))
rat=np.array(rat).T;paths=np.array(paths).T
ok=np.isfinite(rat).all(1);rat=rat[ok];paths=paths[ok];j=j[ok]
e=g.iloc[j].copy();e['year']=e.index.year
for name,k in [('normal',1),('burst',1.5),('large',2)]:
 hit=rat>=k;idx=hit.argmax(1)
 e[name]=np.where(hit.any(1),10*(idx+1),70)
 e[name+'path']=np.where(hit.any(1),paths[np.arange(len(j)),idx],'-')
e['up10']=p[i[j+1]]>p[i[j]]
e['quiet60']=(rat[:,5]<1)
e.to_csv(R/'episodes.csv')
out=[]
for y in ['all',*range(2016,2026)]:
 for name,m in dict(all=e.q>0,slow=e.recent<.7,fast=e.recent>=1,expand=e.bb>1.2,contract=e.bb<.8,top=e.pos>.8,bottom=e.pos<.2).items():
  a=e[m if y=='all' else m&(e.year==y)]
  out.append([y,name,len(a),*[(a.normal<=h).mean() for h in [10,20,30,60]],*[(a.burst<=h).mean() for h in [10,30,60]],(a.large<=60).mean(),a.up10.mean(),a.quiet60.mean()])
s=pd.DataFrame(out,columns='year group N exit10 exit20 exit30 exit60 burst10 burst30 burst60 large60 up10 quiet60'.split()).round(4)
s.to_csv(R/'summary.csv',index=False)
print(s.head(7).to_string(index=False));print(e.burstpath.value_counts(),e.normalpath.value_counts())
# Expansion confirmed by close, then evaluate a separate 10-minute block
b=e[(e.burst<=50)&e.burstpath.isin(['U','D'])].copy()
u=t.get_indexer(b.index+pd.to_timedelta(b.burst,unit='min'))
assert (u>0).all()
side=np.where(b.burstpath=='U',1,-1)
b['move']=side*(p[u+10]-p[u]);b['follow']=b.move>0
b['net']=np.where(side>0,x.bid_close.values[u+10]-x.ask_close.values[u+1],x.bid_close.values[u+1]-x.ask_close.values[u+10])
b.to_csv(R/'follow.csv')
print(b.groupby('burstpath')[['follow','move','net']].agg(['mean','size']))
print(s[s.group.isin(['fast','slow'])].pivot(index='year',columns='group',values=['exit10','burst10']))
