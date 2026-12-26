from pathlib import Path
import pandas as pd,numpy as np
R=Path(__file__).resolve().parent;P=R.parent
d=pd.read_parquet(P/'v65/candidates.parquet').reset_index(drop=True);T=pd.DatetimeIndex(d.time)
assert T.year.min()==2016 and T.year.max()==2025 and len(d)==69936
m=pd.read_parquet(P/'bars_checked/train_2016_2025/M5.parquet')
m=m[m.full_minutes&m.in_23h_window&~m.ambiguous_close&~m.ambiguous_open].set_index('available_utc')
a=np.arange(-24,25);t=pd.to_datetime((T.asi8[:,None]+a*300000000000).flatten(),utc=True)
C,H,L=[((m['bid_'+k]+m['ask_'+k])/2).reindex(t).values.reshape(len(T),-1) for k in ['close','high','low']]
def label(i,j):
 h=H[:,i+1:j+1].max(1);l=L[:,i+1:j+1].min(1)
 ratio=(C[:,j]-C[:,i])/(h-l)
 return np.select([~np.isfinite(C[:,i:j+1]).all(1),ratio>.30,ratio<-.30],[-1,0,2],1)
d['year']=T.year;d['local']=label(12,24);d['prior']=label(0,12)
h=H[:,1:25].max(1);l=L[:,1:25].min(1);w=h-l;center=(h+l)/2
d['top']=h;d['bottom']=l
r=C[:,:25]>center[:,None]
d['cross']=(r[:,1:]!=r[:,:-1]).sum(1)
d['stable']=(d.local==1)&(d.prior==1)&(d.cross>=3)&(abs(C[:,24]-C[:,0])<=.25*w)
d['pos']=(C[:,24]-l)/w
d['edge']=np.select([d.pos<=.2,d.pos>=.8],[1,-1],0)
for u in [15,30,60,120]:
 j=24+u//5;d['y'+str(u)]=label(24,j)
 d['stay'+str(u)]=(H[:,25:j+1].max(1)<=h+.1*w)&(L[:,25:j+1].min(1)>=l-.1*w)
 d['return'+str(u)]=np.where(C[:,24]<center,H[:,25:j+1].max(1)>=center,L[:,25:j+1].min(1)<=center)
q=np.load(R/'dense.npz');assert np.array_equal(q['T'],T.asi8[T.year>=2024])
for k in ['L','B']:
 p=q[k];mask=d.year>=2024
 d.loc[mask,k]=p.argmax(1);d.loc[mask,k+'p']=p.max(1);d.loc[mask,k+'r']=p[:,1]
 for j in range(3):
  u=d[k]==j;d.loc[u,k+'top']=d.loc[u,k+'p']>=d.loc[u&(d.year==2024),k+'p'].quantile(.8)
d['both']=(d.L==1)&(d.B==1)
d.to_csv(R/'states.csv',index=False)
rows=[]
for name,g in [('history',d),('early',d[d.year<=2020]),('late',d[d.year>=2021]),('test',d[d.year==2025])]:
 sets={'any':g,'range':g[g.local==1],'stable':g[g.stable],'edge':g[g.stable&(g.edge!=0)],'trendBG':g[g.stable&(g.state!=0)],'flatBG':g[g.stable&(g.state==0)]}
 if name=='test':
  for k in ['L','B']:
   for j in range(3):
    t=g[g[k]==j];sets[k+str(j)]=t;sets[k+str(j)+'top']=t[t[k+'top']==True]
  sets.update(both=g[g.both],agree=g[g.both&g.stable],strict=g[g.both&(g.Ltop==True)&(g.Btop==True)])
 for key,t in sets.items():
  for horizon in [15,30,60,120]:
   u=str(horizon);b=t[(t['y'+u]>=0)&(t.local>=0)&(t.prior>=0)]
   y=b['y'+u]
   match=int(key[1]) if key.startswith(('L','B')) else 1
   rows.append([name,key,horizon,len(b),b.date.nunique(),(y==0).mean(),(y==1).mean(),(y==2).mean(),(y==match).mean(),b['stay'+u].mean(),(b['stay'+u]&(y==1)).mean(),b['return'+u].mean()])
s=pd.DataFrame(rows,columns='sample group horizon n days up flat down match stay joint center'.split())
s.to_csv(R/'future.csv',index=False)
print(s[(s['sample']=='test')&(s.horizon==60)].round(3).to_string(index=False))
print('stable',d.stable.sum(),d[d.stable].state.value_counts())
