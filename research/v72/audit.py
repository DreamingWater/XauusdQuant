from fitdata import *
from sklearn.metrics import roc_auc_score
p=pd.read_csv(R/'pairs.csv')
assert len(z)==7329*16 and not z.duplicated(['id','delay','end']).any()
assert d.id.nunique()==len(d)==12395 and d.year.max()==2025
assert d.focus.sum()==188 and set(d.id[d.focus])==set(pd.read_csv(R.parent/'v69/positive.csv').id)
assert (pd.to_datetime(d['asof'])<d.time).all()
g=pd.read_parquet(R.parent/'r7_run/grid.parquet')
assert g.index.max().year==2025
quotes={}
for k in range(0,121,5):
 t=d.time+pd.Timedelta(minutes=k,seconds=1);q=g.reindex(t);q.index=d.id
 assert ((q.when-t.array.asi8/1e6)[d.status=='test'].between(1,60000)).all()
 quotes[k]=q
rows=[];diag=[]
for (j,h),t in z.groupby(['delay','end']):
 b=quotes[j].loc[t.id];e=quotes[h].loc[t.id];mid=(b.ask+b.bid)/2
 assert np.allclose((e.bid-b.ask)*10000/mid-3,t.long)
 assert np.allclose((b.bid-e.ask)*10000/mid-3,t.short)
 moves=np.stack([((quotes[k].loc[t.id].ask+quotes[k].loc[t.id].bid)/2/mid-1)*1e4 for k in range(j+5,h+1,5)],1)
 assert np.array_equal((abs(moves)>=20).any(1),t.big)
 assert np.array_equal(moves[:,-1]>0,t.up)
 for cutoff in [.2,.4,.6,.8]:
  u=t[t.alert>=cutoff]
  rows.append([j,h,cutoff,len(u),u.big.mean(),u.big.sum()/t.big.sum(),(u.up==(u.special>.5)).mean(),np.where(u.special>.5,u.long,u.short).mean() if len(u) else np.nan])
 if h==120:
  for name,mask in [('All',np.ones(len(t),bool)),('Break',t.event>=5),('E6',t.event==6),('E7',t.event==7),('Pos',t.focus),('P6',t.focus&(t.event==6)),('P7',t.focus&(t.event==7))]:
   u=t[mask];b0=d.loc[u.id];gross=moves[mask,-1]*u.side.values
   diag.append([name,j,len(u),b0.base.mean(),b0.Avg.mean(),gross.mean(),gross.mean()-u.orig.mean(),u.orig.mean(),(u.orig>0).mean(),(gross>0).mean(),(u.orig.values>b0.base.values+1e-6).mean()])
for k in ['event','year','state','period']:
 assert np.array_equal(d.loc[p.plus,k],d.loc[p.minus,k])
assert (d.loc[p.plus,'date'].values!=d.loc[p.minus,'date'].values).all()
pd.DataFrame(rows,columns='delay end cut n precision recall accuracy mean'.split()).to_csv(R/'threshold.csv',index=False)
f=pd.DataFrame(diag,columns='group delay n base avg gross cost net win accuracy better'.split());f.to_csv(R/'cost.csv',index=False)
print(f[f.delay==15].round(3).to_string(index=False))
print('audit passed')
