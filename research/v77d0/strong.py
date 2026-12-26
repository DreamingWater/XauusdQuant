from maps import *
guard();rows=[]
for k in TF:
 for y in range(2016,2026):
  d=pd.read_parquet(R/'exact'/f'out-{k}.parquet',columns='side method edge near far atr result move'.split(),filters=[('year','==',y),('uniqueHit','==',True)])
  d['wb']=np.floor(10*(d.near-d.far).abs()/d.atr+1e-6).clip(upper=10)
  d['db']=np.floor(d.edge*4).clip(upper=12)
  d['bounce']=d.result==1
  base=d.groupby(['side','db','wb','method'],observed=True).agg(n=('result','size'),rate=('bounce','mean'),ret=('move','mean')).unstack('method')
  for name in ['near','random']:
   q=base.loc[:,base.columns.get_level_values(1).isin(['best',name])].dropna()
   w=q.n.min(axis=1)
   rows.append([k,y,name,w.sum(),*(np.average(q[x][a],weights=w) for x in ['rate','ret'] for a in ['best',name])])
s=pd.DataFrame(rows,columns='tf year control weight best other bestMove otherMove'.split())
s['delta']=s.best-s.other;s['moveDelta']=s.bestMove-s.otherMove
s.to_csv(R/'strong.csv',index=False)
for (k,n),g in s[s.year>=2021].groupby(['tf','control']):print(k,n,np.average(g.delta,weights=g.weight).round(4),sum(g.delta>0),np.average(g.moveDelta,weights=g.weight).round(4))
