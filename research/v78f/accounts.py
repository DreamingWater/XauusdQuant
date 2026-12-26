from stats_f import *
curves=[];rows=[]
for lag,t in d[d.key>0].groupby('lag'):
 for label,g0 in groups(t).items():
  for mode in ['fixed','nominal','risk','cap','half']:
   cash=100000;end=0;OZ=[]
   for r in g0.itertuples():
    if r.D<end:continue
    size={'fixed':10,'nominal':cash/r.mid,'risk':.005*cash/r.atr,'cap':min(.005*cash/r.atr,cash/r.mid),'half':min(.005*cash/r.atr,.5*cash/r.mid)}[mode]
    pnl=r.net*size
    OZ.append((r.year,pnl,size,size*r.mid/cash,r.net))
    cash+=pnl;end=r.D+r.duration
    curves.append([lag,label,mode,r.key,r.D,end,size,pnl,cash])
   a=pd.DataFrame(OZ,columns=['year','pnl','size','exposure','net'])
   equity=np.r_[100000,100000+a.pnl.cumsum()]
   rows.append([lag,label,mode,len(a),a.net.sum(),100*(a.pnl>0).mean(),cash,100*((cash/100000)**.1-1),100*(1-equity/np.maximum.accumulate(equity)).max(),a.exposure.max(),a[a.year.between(2021,2023)].pnl.sum()])
c=pd.DataFrame(curves,columns='lag set mode key D end size pnl cash'.split())
c.to_csv(O/'curves.csv',index=False)
m=pd.DataFrame(rows,columns='lag set mode n oneoz win cash annual DD maxLev middle'.split())
m.to_csv(O/'accounts.csv',index=False)
print(m[(m.set=='two')|((m['mode']=='cap')&(m.lag==1000))].round(4).to_string(index=False))
print('worst',c[(c.lag==1000)&(c['mode']=='cap')&(c.set=='two')].merge(v[['key','year']]).groupby('year').pnl.sum())
