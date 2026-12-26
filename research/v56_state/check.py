from pathlib import Path
import numpy as np,pandas as pd
R=Path(__file__).resolve().parent
g=pd.read_csv(R/'events.csv.gz',keep_default_na=False)
x=pd.read_parquet(R.parent/'bars_checked/train_2016_2025/M1.parquet',columns=['available_utc','bid_high','bid_low','bid_close','ask_close'])
i=pd.Index(x.available_utc).get_indexer(pd.to_datetime(g.time,utc=True))
assert min(i)>=60
j=i[:,None]+np.arange(-29,1);k=i[:,None]+np.arange(1,11)
hi=x.bid_high.values;lo=x.bid_low.values
a=hi[j].max(1);b=lo[j].min(1);w=a-b
f=hi[k].max(1);l=lo[k].min(1)
c=x.bid_close.values[i]
dist=np.minimum(a-c,c-b)/w
p=(x.ask_close.values+x.bid_close.values)/2
v=np.sqrt((np.diff(p[i[:,None]+np.arange(-10,1)])**2).sum(1))
g['stay']=(f<=a)&(l>=b)
g['up']=p[i+10]>p[i]
g['span']=w
g['next']=f-l
g['rv']=v
hour=g.block%100
for col in ['span','next','rv']:
 g[col+'med']=g.groupby(hour)[col].transform(lambda a:a.shift(6).rolling(120,min_periods=60).median())
g['small']=g.next<g.nextmed
g['narrow']=w<.7*g.spanmed
g['middle']=dist>=.3
g['s']=pd.cut(w/g.spanmed,[0,.5,.75,1,1.5,2,100])
g['d']=np.floor(dist*10)
g['v']=pd.cut(v/g.rvmed,[0,.5,.75,1,1.5,2,100])
g=g.dropna().copy()
r=g.current=='R';co=g.bb=='contract'
out=[]
for name,m in [('R',r),('RC',r&co),('RE',r&(g.bb=='expand')),('mid',g.middle),('midRC',g.middle&r&co),('narrow',g.narrow),('narrowR',g.narrow&r),('U',g.current=='U'),('D',g.current=='D')]:
 for y in ['stay','small','up']:
  z=g.groupby(['year',hour,'s','d','v'],observed=True)[y].transform('mean')
  for yr in ['all',*range(2016,2026)]:
   mask=m if yr=='all' else m&(g.year==yr)
   out.append([name,y,yr,mask.sum(),100*g.loc[mask,y].mean(),100*g.loc[mask,y].mean()-100*z[mask].mean(),100*g.loc[mask,y].mean()-100*g.groupby('block')[y].transform('mean')[mask].mean()])
pd.DataFrame(out,columns='state target year N rate diff_matched diff_clock'.split()).round(3).to_csv(R/'checks.csv',index=False)
