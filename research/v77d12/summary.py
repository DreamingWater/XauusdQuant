from engine import *
def combine(kind):
 files=sorted((R/'extended').glob(f'*-{kind}.csv'))
 assert len(files)==120
 return pd.concat([pd.read_csv(x,float_precision='round_trip') for x in files],ignore_index=True)
def risk(g,shift=0):
 prev=np.maximum.accumulate(np.r_[g.start.iat[0],g.maxNav.values[:-1]])-shift
 dd=np.maximum(1-(g.minNav-shift)/prev,g.localDD100 if shift else g.localDD)
 cash=np.maximum(prev-(g.minNav-shift),g.localCashDD)
 return dd.max(),cash.max()
def summarize():
 guard()
 c=combine('curve').merge(pd.read_csv(R/'verified.csv'),on=['block','sc','mode'],validate='1:1')
 o=combine('orders')
 sig=pd.read_csv(R/'signals.csv')
 k=['sc','mode','uid']
 o['change']=o.qty*o.side
 o['leg']=-o.fill*o.change-o.fee
 o['add']=o.reason.eq(2)
 o['cut']=o.reason.eq(3)
 o['stop']=o.reason.eq(4)
 o['halfSpread']=abs(o.qty)*(o.ask-o.bid)/2000
 o['delay']=o.ms-o.request
 u=o.groupby(k).agg(n=('qty','size'),units=('qty','sum'),net=('cash','sum'),leg=('leg','sum'),fee=('fee','sum'),spread=('halfSpread','sum'),adds=('add','sum'),cuts=('cut','sum'),stop=('stop','sum'),peakRisk=('risk','max'),planned=('planned','max'),maxSize=('left','max'),block=('block','first'),entry=('ms','min'),exit=('ms','max')).reset_index().merge(sig,on='uid',validate='m:1')
 assert len(u)==2734*21 and np.allclose(u.units,0) and np.allclose(u.net,u.leg,atol=1e-7)
 assert u.groupby('uid').size().eq(21).all()
 u['year']=u.day.str[:4].astype(int)
 u['week']=pd.to_datetime(u.day).dt.to_period('W').astype(str)
 u['over']=u.net.lt(-100-1e-6)
 c['year']=c.day.str[:4].astype(int)
 z=c.merge(u.groupby(['sc','mode','block']).net.sum().reset_index(),on=['sc','mode','block'],validate='1:1')
 assert len(z)==len(c) and np.allclose(z.balance-z.start,z.net,atol=1e-7)
 rows=[];annual=[];first=[]
 for (sc,mode),g in c.groupby(['sc','mode']):
  v=u[(u.sc==sc)&(u['mode']==mode)]
  assert np.allclose(g.start.values,np.r_[200000.,g.balance.values[:-1]])
  dd,dc=risk(g)
  assert abs(dd-g.dd.max())<1e-8 and abs(dc-g.ddcash.max())<1e-6 and g.free.min()>=0
  fail=g[g.firstFail>0]
  prior=g[g.block!=g.block] if False else g.iloc[:np.flatnonzero(g.firstFail.values>0)[0]] if len(fail) else g
  startDD,startCash=risk(prior,100000)
  first.append([sc,mode,prior.n.sum(),prior.balance.iat[-1]-100000,startDD,startCash,prior.floating.max(),pd.to_datetime(fail.firstFail.iat[0],unit='ms',utc=True) if len(fail) else '',g.free.min()-100000])
  rows.append([sc,mode,len(v),g.balance.iat[-1],v.net.sum(),v.net.mean(),(v.net>0).mean(),v.net[v.net>0].sum()/-v.net[v.net<0].sum(),dd,dc,g.floating.max(),g.grossFloat.max(),g.margin.max(),g.free.min(),g.ozHours.sum(),v.fee.sum(),v.spread.sum(),v.planned.mean(),v.peakRisk.max(),v.over.sum(),v.net.min(),v.net.max(),v.stop.sum(),v.adds.gt(0).sum(),v.cuts.gt(0).sum(),g.loc[g.dd.idxmax(),'day'],g.loc[g.floating.idxmax(),'day']])
  for y,h in g.groupby('year'):
   annual.append([sc,mode,y,h.n.sum(),h.balance.iat[-1]-h.start.iat[0],*risk(h),h.floating.max(),h.margin.max(),h.ozHours.sum()])
 stats=pd.DataFrame(rows,columns='sc mode n end net per win pf dd cashDD floating rawFloat margin minFree ozHours fees spread meanPlan peakRisk over worst best stop added reduced ddDate floatDate'.split())
 stats.to_csv(R/'summary.csv',index=False)
 pd.DataFrame(annual,columns='sc mode year n net dd cashDD floating margin ozHours'.split()).to_csv(R/'annual.csv',index=False)
 pd.DataFrame(first,columns='sc mode validN endBefore ddBefore cashDDBefore floatBefore failed minFreeShadow'.split()).to_csv(R/'capital.csv',index=False)
 sub=pd.read_csv(R/'subset.csv')
 sub['net']=sub.groupby('mode').balance.diff().fillna(sub.balance-100000)
 sub.groupby('mode').agg(n=('net','size'),net=('net','sum'),dd=('dd','max'),floating=('floating','max'),margin=('margin','max')).to_csv(R/'filtered.csv')
 c.to_csv(R/'curve.csv',index=False)
 u.to_csv(R/'trades.csv',index=False)
 o.to_csv(R/'orders.csv',index=False)
 pairs=[]
 rng=np.random.default_rng(7712)
 for sc in SC:
  y=u[u.sc==sc]
  for era,v in [('all',y),('early',y[y.year<=2020]),('late',y[y.year>=2021])]:
   p=v.pivot(index=['week','uid'],columns='mode',values='net')
   w=p.groupby(level=0).sum();n=p.groupby(level=0).size().values
   draws=rng.multinomial(len(w),np.full(len(w),1/len(w)),size=5000)
   for i in range(1,7):
    for ref in [0,6]:
     if i==ref:continue
     mean=(draws@(w[i]-w[ref]).values)/(draws@n)
     arr=p[i]-p[ref]
     pairs.append([sc,era,i,ref,arr.mean(),*np.quantile(mean,[.025,.975]),(arr>0).mean(),p[i].sum()])
 pd.DataFrame(pairs,columns='sc era mode ref delta lo hi better net'.split()).to_csv(R/'paired.csv',index=False)
 print(stats.query("sc=='main'")[['mode','end','dd','floating','over','worst','ozHours']].round(2))
if __name__=='__main__':summarize()
