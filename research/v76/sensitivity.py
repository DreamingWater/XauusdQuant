from charts import *
z=read('touch');rows=[]
for (pad,h),t in z.groupby(['pad','horizon']):
 assert len(t)==389 and t.gap.max()<120
 rows.append([pad,h,t.ever.sum(),sum(t['first']==1),sum(t['first']==-1),sum(t['first']==0),t.net.mean()+3,t.net.mean(),sum(t.groupby('year').net.mean()>0)])
f=pd.DataFrame(rows,columns='pad horizon ever target stop timeout spreadOnly net years'.split());print(f.round(2).to_string(index=False));f.to_csv(R/'edgeStats.csv',index=False)
a=d[(d.year==2025)&(d.y60>=0)].copy()
v=m.reindex(pd.to_datetime((pd.DatetimeIndex(a.time).asi8[:,None]+np.arange(1,13)*300000000000).flatten(),utc=True)).values.reshape(-1,12,4)
h=v[:,:,1].max(1);l=v[:,:,2].min(1);score=abs(v[:,-1,3]-a.close)/(h-l)
assert np.array_equal(score<=.30,a.y60==1)
rows=[]
for k,t in [('all',a),('stable',a[a.stable]),('both',a[a.both]),('high',a[a.time.isin(g.time)])]:
 ix=a.index.get_indexer(t.index);w=t.top-t.bottom
 for j in [.2,.3,.4,.5]:
  rows.append([k,j,len(t),(score.loc[t.index]<=j).mean(),((h[ix]<=t.top+j*w)&(l[ix]>=t.bottom-j*w)).mean()])
f=pd.DataFrame(rows,columns='group threshold n flat stay'.split());print(f.round(3).to_string(index=False));f.to_csv(R/'sensitivity.csv',index=False)
