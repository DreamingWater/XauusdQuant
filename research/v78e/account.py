from analysis_e import *
curve=[]
for (delay,mult),g in z[z.draw==0].groupby(['delay','mult']):
 g=g.sort_values(['D','key'])
 for label,s in [('all',g),('shortHV',g[(g.vol>=10)&(g.cost<=.5)&(g.side==-1)]),('bothstrong',g[(g.vol>=10)&(g.cost<=.5)&(g.body>=.5)]),('focus',g[g.key.isin(a[a.focus].key)])]:
  if mult==-1 and label!='all':continue
  for plan in ['net','bracket']:
   cash=100000;end=0
   for r in s.itertuples():
    if r.D<end:continue
    units=min(.005*cash/r.atr,cash/r.mid)
    profit=units*getattr(r,plan)
    cash+=profit;end=r.D+(r.endms if plan=='net' else r.exitms)
    curve.append([delay,mult,label,plan,r.key,r.D,end,profit,cash])
c=pd.DataFrame(curve,columns='delay mult label plan key D end profit cash'.split())
c.to_csv(O/'account.csv',index=False)
stats=[]
for k,v in c.groupby(['delay','mult','label','plan']):
 assert (v.D.values[1:]>=v.end.values[:-1]).all()
 equity=np.r_[100000,v.cash]
 stats.append([*k,len(v),100*(v.profit>0).mean(),equity[-1],100*((equity[-1]/1e5)**.1-1),100*(1-equity/np.maximum.accumulate(equity)).max()])
t=pd.DataFrame(stats,columns='delay mult label plan n win endCash CAGR drawdown'.split())
t.to_csv(O/'balance.csv',index=False)
print(t.round(3).to_string(index=False))
guard()
