from pathlib import Path
import numpy as np,pandas as pd
R=Path(__file__).resolve().parent
d=pd.read_csv(R/'results.csv',parse_dates=['time']).rename(columns={'atr_y':'atr','atr_x':'atrPrice'})
keys='base fixed wide atr structure trail protect clock half'.split()
g=d[d.focus];g.to_csv(R/'focus.csv',index=False);p=g[g.base.notna()]
rng=np.random.default_rng(70);w=np.zeros((20000,60));idx=rng.integers(60,size=(20000,20))
for k in range(3):np.add.at(w,(np.arange(20000)[:,None],(idx+k)%60),1)
def ci(t,y):
 m=(t.year-2021)*12+t.time.dt.month-1
 n=w@np.bincount(m,minlength=60);v=w@np.bincount(m,weights=y,minlength=60)
 return np.quantile(v[n>0]/n[n>0],[.025/27,1-.025/27])
def solo(t,key):
 end=t.time.min();l=[]
 for _,r in t.iterrows():
  if r.time>=end:
   l.append(r[key]);end=r.time+pd.Timedelta(minutes=(120 if key=='base' else r[key+'Min'])+2)
 return np.mean(l)
rows=[];annual=[];distribution=[]
for event in [0,6,7]:
 a=g if not event else g[g.event==event]
 for k in keys:
  t=a.dropna(subset=[k]);y=t[k];dif=y-t.base;day=t.groupby('date')[k].sum();yr=t.groupby('year')[k].mean()
  lo,hi=ci(t,y);dl,dh=ci(t,dif)
  r=dict(E=event,rule=k,n=len(t),dates=len(day),mean=y.mean(),median=y.median(),win=(y>0).mean(),gain=y[y>0].mean(),loss=y[y<0].mean(),pf=y[y>0].sum()/-y[y<0].sum(),stress=y.mean()-3,trim=y.sort_values().iloc[:-5].mean(),noDay=y[t.date!=day.idxmax()].mean(),bestDay=day.idxmax(),segment=t.drop_duplicates('segment')[k].mean(),solo=solo(t,k),years=sum(yr>0),lo=lo,hi=hi,delta=dif.mean(),deltaLo=dl,deltaHi=dh,worst=y.min(),tail=y[y<=y.quantile(.1)].mean())
  r['pass']=len(day)>=30 and len(t)>=len(a)*.98 and r['years']>=4 and min(r[x] for x in ['stress','trim','noDay','segment','solo','lo'])>0
  rows.append(r);annual.append(dict(E=event,rule=k,**{str(i):v for i,v in yr.items()}))
 for name,b in a.dropna(subset=['base']).groupby(a.base>0):
  distribution.append([event,name,len(b),*b[['base','mfe','mae','pre','peakMin','R']].median().values])
s=pd.DataFrame(rows);s.to_csv(R/'scores.csv',index=False);pd.DataFrame(annual).to_csv(R/'annual.csv',index=False)
pd.DataFrame(distribution,columns='E win n median mfe mae pre peakMin R'.split()).to_csv(R/'dist.csv',index=False)
d.groupby(['year','event'])[keys].mean().to_csv(R/'universe.csv')
print(s.pivot(index='rule',columns='E',values='mean').round(2))
print(s[s.rule.eq('base')|s.groupby('E')['mean'].transform('max').eq(s['mean'])][['E','rule','n','dates','mean','trim','noDay','bestDay','segment','solo','years','lo','deltaLo']].round(2).to_string(index=False));print('pass',s['pass'].sum(),s.deltaLo.max());print(len(p),len(d.dropna(subset=['base'])))
