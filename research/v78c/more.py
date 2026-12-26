from stats import *
from scipy.optimize import linear_sum_assignment
f=w[~w.inside].copy()
pairs=[]
for grade in 'AB':
 x=f[f.grade=='C'].reset_index(drop=True);y=f[f.grade==grade].reset_index(drop=True)
 diff=lambda col:abs(x[col].values[:,None]-y[col].values)
 cost=diff('dist')+abs(np.log(x.width.values[:,None]/y.width.values))+diff('year')*.1
 cost[(diff('side')>0)|(diff('key')==0)|(diff('year')>2)|(diff('dist')>.5)|(abs(np.log(x.width.values[:,None]/y.width.values))>np.log(2))]=1e4
 i,j=linear_sum_assignment(cost)
 for l,r in zip(i,j):
  if cost[l,r]<1e4:pairs.append([grade,x.key[l],y.key[r],x.reaction[l],y.reaction[r],x.cross[l],y.cross[r],x.hold[l],y.hold[r]])
q=pd.DataFrame(pairs,columns='grade Ckey otherKey Cr Or Ccross Ocross Chold Ohold'.split())
q.to_csv(O/'pairs.csv',index=False)
for g,b in q.groupby('grade'):print(g,len(b),sum(b.Cr=='reverse'),sum(b.Or=='reverse'),b.iloc[:,5:].sum().tolist())
rows=[];pauses=[]
for r in a.itertuples():
 with np.load(O/f'{r.key}.npz') as d:t0=d['t'];bid=d['b']*.001;ask=d['h']*.001
 mid=(bid+ask)/2;s=r.side
 for h in f[f.key==r.key].itertuples():
  j=t0.searchsorted(round(h.minute*M));x=s*(mid[j:t0.searchsorted(t0[j]+5*M,'right')]-h.price)/r.M5_atr
  pauses.append([h.key,h.grade,abs(x).max()<1])
 for h in t[(t.key==r.key)&(t['mode']=='now')].itertuples():
  if not r.AB_wide>=1:continue
  j=t0.searchsorted(1000 if h.scenario=='base' else 3000)
  y=s*((bid if s==1 else ask)[j:t0.searchsorted(60*M,'right')]-h.entry)
  idx=np.flatnonzero((y<=s*(r.wide-h.entry))|(y>=s*(r.AB_target-h.entry)))
  n=idx[0] if len(idx) else len(y)-1
  profit=y[n]-h.fee
  if r.pass2:assert np.isclose(profit,h.bracket)
  rows.append([r.key,r.year,r.utc,h.scenario,r.AB_wide,r.weak,profit,profit/(r.risk_wide+h.fee),('time' if not len(idx) else 'goal' if y[n]>0 else 'stop'),t0[j+n]/M])
e=pd.DataFrame(rows,columns='key year utc scenario ratio weak pnl R reason mins'.split())
e.to_csv(O/'expand.csv',index=False)
print(pd.DataFrame(pauses,columns=['key','g','pause']).groupby('g').pause.sum())
for (sc,l),b in e.groupby(['scenario',pd.cut(e.ratio,[1,1.5,2,999],right=False)] ,observed=True):
 print(sc,l,len(b),sum(b.pnl>0),b.reason.value_counts().to_dict(),b[['pnl','R']].mean().round(3).to_dict(),round(b[b.year<2025].pnl.sum(),3),round(b.pnl.sum(),3))
b=e[(e.scenario=='base')&(e.ratio>=2)]
print('18',b.groupby('year').pnl.sum(),b.pnl.median(),b.nlargest(2,'pnl').pnl.sum(),b.utc.str[:10].nunique())
print('valid',len(json.loads((O/'lines.json').read_text())),sum(bool(x) for x in json.loads((O/'lines.json').read_text()).values()))
print(f.groupby('grade').isolated.sum())
