from fitdata import *
from scipy.spatial.distance import cdist
from sklearn.metrics import roc_auc_score
b=a[(a.delay==15)&(a.event>=5)].set_index('id').copy()
f=x[x.delay==0].set_index('id')
g=x[x.delay==15].set_index('id')
cols='width score vol12 spread breakDist'.split()
f['score']=d.score
V=f[cols];V=(V-V.mean())/V.std()
pairs=[]
for _,t in b.groupby(['year','event','state','period']):
 p=t[t.orig>=20];q=t[t.orig<=-20]
 if not len(p)*len(q):continue
 D=cdist(V.loc[p.index],V.loc[q.index])/np.sqrt(len(cols))
 D[p.date.values[:,None]==q.date.values]=np.inf
 used=set()
 for k in D.argsort(axis=None):
  i,j=np.unravel_index(k,D.shape);u=p.index[i];v=q.index[j]
  if D[i,j]>.75:break
  if u in used or v in used:continue
  used.update([u,v]);pairs.append([u,v,D[i,j],d.event[u],d.year[u]])
P=pd.DataFrame(pairs,columns=['plus','minus','dist','event','year'])
assert pd.concat([P.plus,P.minus]).is_unique
P.to_csv(R/'pairs.csv',index=False)
g['aligned']=(b.special-.5)*b.side
g['flow']=g.tick_imbalance*g.side
g['first15']=g[['bar1','bar2','bar3']].sum(axis=1)
rows=[]
for e in [0,6,7]:
 t=P if not e else P[P.event==e]
 for k in ['bar1','bar2','bar3','first15','breakDist','reentry','give','er','m_expand','flow','aligned']:
  p=g.loc[t.plus,k].values;q=g.loc[t.minus,k].values;dif=p-q
  rows.append([e,k,len(t),p.mean(),q.mean(),dif.mean(),(dif>0).mean()+.5*(dif==0).mean(),sum(pd.Series(dif).groupby(t.year.values).mean()>0)])
r=pd.DataFrame(rows,columns='E feature n pos neg diff rank years'.split())
r.to_csv(R/'differences.csv',index=False);print(P.event.value_counts());print(r[r.E==0].round(3).to_string(index=False))
rows=[]
for (j,h),t in z.groupby(['delay','end']):
 v=x[x.delay==j].set_index('id').loc[t.id,'v12']
 rows.append([j,h,roc_auc_score(t.big,v),len(t[t.alert>=.6]),t.loc[t.alert>=.6,'big'].sum()/t.big.sum()])
pd.DataFrame(rows,columns=['delay','end','vol','alertsN','recall']).to_csv(R/'vol.csv',index=False)
