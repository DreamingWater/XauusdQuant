from engine import *
guard()
u=pd.read_csv(R/'trades.csv');o=pd.read_csv(R/'orders.csv')
c=pd.read_csv(R/'curve.csv')
rows=[];dif=[];paths=[]
for (sc,k),g in u.groupby(['sc','mode']):
 a=o[(o.sc==sc)&(o['mode']==k)]
 raw=a.sort_values('ms').groupby('uid')
 at=raw.first().loc[g.uid];last=raw.last().loc[g.uid]
 assert np.allclose(at.reason,1) and last.reason.isin([4,5]).all()
 assert (at.ms.values==g.entry.values).all()
 base=g.net.sum()
 for subset,mask in [('all',np.ones(len(g),dtype=bool)),('long',g.side==1),('short',g.side==-1),('clean',(g.gap<=120)&(g.stale<=5)),('early',g.year<=2020),('late',g.year>=2021)]:
  s=g[mask];f=s.net
  rows.append([sc,k,subset,len(f),f.sum(),f.mean(),(f>0).mean(),f[f<=f.quantile(.05)].mean(),s.spread.sum(),s.fee.sum(),f.sum()+s.spread.sum()+s.fee.sum(),s.over.sum()])
 if k in [1,2,3,4,5]:
  ref=6 if k<=3 else 0
  x=u[(u.sc==sc)&(u['mode']==ref)].set_index('uid').loc[g.uid]
  assert np.array_equal(x.entry,g.entry)
  change=g.net.values-x.net.values
  acted=(g.adds+g.cuts).values>0
  assert np.allclose(change[~acted],0,atol=1e-7)
  for label,sel in [('acted',acted),('win',acted&(x.net.values>0)),('loss',acted&(x.net.values<=0))]:
   dif.append([sc,k,ref,label,sel.sum(),change[sel].sum(),change[sel].mean(),sum(change[sel]>0),x.net.values[sel].mean(),g.net.values[sel].mean()])
 # Worst account marked losses with sub-position actions
 block=c[(c.sc==sc)&(c['mode']==k)].nlargest(1,'floating').iloc[0]
 for r in a[a.block.eq(block.block)].itertuples():
  paths.append([sc,k,r.day,block.block,block.floating,block.floatTime,r.uid,r.side,r.ms,r.qty,r.fill,r.left,r.avg,r.fee,r.cash,r.reason])
pd.DataFrame(rows,columns='sc mode subset n net avg win es5 spread fee midGross over'.split()).to_csv(R/'decomposition.csv',index=False)
pd.DataFrame(dif,columns='sc mode ref group n delta mean improved before after'.split()).to_csv(R/'marginal.csv',index=False)
pd.DataFrame(paths,columns='sc mode day block floating floatTime uid side ms qty fill remaining avg fee cash reason'.split()).to_csv(R/'worst.csv',index=False)
print(pd.read_csv(R/'marginal.csv').query("sc=='main' and group=='acted'").round(2).to_string(index=False))
