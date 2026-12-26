from pipeline import *
def analyze(key,flag):
 choose(flag)
 base=maps.R
 dest=base/f'metrics-{key}.csv'
 if dest.exists():return
 f=frame(key)
 m=pd.read_parquet(base/f'map-{key}.parquet',columns=['side','j','rank','age','converted','peak','score','events','held','dist','edge','track'])
 top=m[m['rank']==1]
 z=m.groupby(['j','side']).size()
 pd.DataFrame([dict(period=key,bars=len(f),snapshots=m.j.nunique(),zones=len(m),peaks=m.peak.mean(),three=(z>=3).sum()/((len(f)-29)*2),absent=1-len(z)/((len(f)-29)*2),age0=(m.age==0).mean(),flip=m.converted.sum(),tracks=m.track.nunique(),medianAge=m.age.median(),inside=(top.edge<=0).mean())]).to_csv(base/f'coverage-{key}.csv',index=False)
 del m,top,z
 cols='j side time edge score method peak converted votes available complete continuous wait touched result reclaim move year uniqueHit sameYear indexTouch'.split()
 d=pd.read_parquet(base/f'out-{key}.parquet',columns=cols)
 d=d[d.complete].copy()
 d['bounce']=d.result.eq(1);d['broken']=d.result.eq(-1)
 d['undecided']=d.result.eq(0)&d.touched
 d['month']=d.time.dt.month+12*(d.year-2016)
 rows=[];diff=[]
 def calc(g,section,value):
  t=g[g.touched];u=t[t.uniqueHit]
  if not len(g):return
  rows.append([key,section,value,len(g),g.touched.mean(),len(t),t.bounce.mean(),t.broken.mean(),t.undecided.mean(),len(u),u.bounce.mean(),u.broken.mean(),u.undecided.mean(),u.loc[u.broken,'reclaim'].mean(),u.move.mean(),u.edge.mean()])
 for label,mask in [('early',d.year<2021),('late',d.year>=2021),('cont',(d.year>=2021)&d.continuous),('sameYear',(d.year>=2021)&d.sameYear)]:
  for method,g in d[mask].groupby('method',observed=True):calc(g,label,str(method))
 for (yr,method),g in d.groupby(['year','method'],observed=True):calc(g,'year'+str(yr),str(method))
 u=d[(d.year>=2021)&(d.method=='near')].copy()
 for name in ['side','peak','converted']:
  for v,g in u.groupby(name):calc(g,name,str(v))
 u['bucket']=np.minimum(3,u.votes)
 for v,g in u[u.available==4].groupby('bucket'):calc(g,'votes',str(v))
 for v,g in u.groupby(pd.cut(u.edge,[0,.5,1,2,6]),observed=True):calc(g,'distance',str(v))
 for (yr,side),g in u.groupby(['year','side']):calc(g,'direction'+str(yr),str(side))
 rng=np.random.default_rng(770)
 for label,mask in [('early',d.year<2021),('late',d.year>=2021)]:
  for side in [0,1,-1]:
   g=d[mask & d.uniqueHit & (d.side.ne(0) if side==0 else d.side.eq(side))]
   months=np.arange(60)+(60 if label=='late' else 0)
   ids=rng.integers(60,size=(5000,60))
   def stat(k):
    r=g[g.method==k].groupby('month').bounce.agg(['sum','size']).reindex(months,fill_value=0).to_numpy()
    x=r[ids].sum(1);return r[:,0].sum()/r[:,1].sum(),x[:,0]/np.maximum(x[:,1],1)
   a,sa=stat('near')
   for k in ['random','fixed','best']:
    b,sb=stat(k)
    diff.append([key,label,side,k,a,b,a-b,*np.quantile(sa-sb,[.025,.975])])
 pd.DataFrame(diff,columns='tf period side comparator nearRate otherRate delta lo hi'.split()).to_csv(base/f'diff-{key}.csv',index=False)
 pd.DataFrame(rows,columns='tf section group snapshots touchRate touches rawBounce rawBreak rawPending unique bounce broken pending fake moveATR edgeATR'.split()).to_csv(dest,index=False)
 print(key,flag,len(d),flush=True)
if __name__=='__main__':
 for flag in [False,True]:
  for key in TF[::-1]:
   choose(flag)
   if (maps.R/f'out-{key}.parquet').exists():guard();analyze(key,flag)
