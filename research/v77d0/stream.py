from pipeline import *
import gc
from collections import defaultdict
def summarize(k,flag):
 choose(flag);base=maps.R
 f=frame(k)
 res=defaultdict(lambda:np.zeros(13));sums=np.zeros(9);dist=[];mc=[];mt=[];tests=0
 for y in range(2016,2026):
  years=np.where(f.index.year==y)[0]
  filters=[('j','>=',int(years[0])),('j','<=',int(years[-1]))]
  m=pd.read_parquet(base/f'map-{k}.parquet',filters=filters)
  assert m.time.eq(f.index[m.j]).all() and (m.j-m.birth==m.age).all()
  g=m.groupby(['j','side'])
  assert g.strong.sum().eq(1).all() and m['rank'].eq(g.dist.rank(method='first')).all()
  assert np.allclose(m.loc[m.strong,'score'],g.score.max().reindex(pd.MultiIndex.from_frame(m.loc[m.strong,['j','side']])).values)
  assert m.groupby('track').j.diff().dropna().eq(1).all()
  assert (m.groupby('track').center.diff().abs().fillna(0)<=.35*m.atr+1e-8).all()
  z=g.size()
  sums+=np.array([len(m),m.j.nunique(),m.peak.sum(),z.ge(3).sum(),len(z),m.age.eq(0).sum(),m.converted.sum(),(m.edge.le(0)&m['rank'].eq(1)).sum(),m.age.sum()])
  if flag:
   p=pd.read_parquet(R/f'map-{k}.parquet',columns=['j','side','rank','center'],filters=filters)
   v=m.loc[m['rank']==1,['j','side','center','atr']].merge(p[p['rank']==1],on=['j','side'],how='outer',validate='1:1')
   dist.append((v.center_x-v.center_y).abs()/v.atr)
   del p,v
  del m,g,z
  cols='j side time edge near far atr method peak converted votes available complete continuous touched result reclaim move year uniqueHit sameYear indexTouch wait'.split()
  d=pd.read_parquet(base/f'out-{k}.parquet',columns=cols,filters=[('year','==',y)])
  assert d.time.eq(f.index[d.j]).all() and not d.duplicated(['j','side','method']).any()
  assert (d.near-d.far).mul(d.side).gt(0).all()
  assert np.allclose((f.close.values[d.j]-d.near)*d.side/d.atr,d.edge)
  d=d[d.complete].copy()
  b=f[['high','low','close']].to_numpy()
  for method,a in d.groupby('method',observed=True):
   for r in a.sample(min(50,len(a)),random_state=y).itertuples():
    tests+=1;h,l,c=b[r.j+1:r.j+15].T
    q=next((i for i in range(6) if (l[i]<=r.near if r.side>0 else h[i]>=r.near)),None)
    assert (q is not None)==r.touched
    if q is None:continue
    assert q+1==r.wait
    result=0;rec=False
    for i in range(q,q+6):
     if r.side*(c[i]-r.near)>=r.atr/2:result=1;break
     if r.side*(c[i]-r.far)<=-.1*r.atr:
      result=-1;rec=any(r.side*(x-r.near)>=0 for x in c[i+1:i+4]);break
    assert result==r.result and rec==r.reclaim and abs((c[q+5]-c[q])*r.side/r.atr-r.move)<1e-7
  d['bounce']=d.result==1;d['broken']=d.result==-1;d['pending']=d.touched&(d.result==0)
  d['month']=d.time.dt.month+12*(y%5)-1
  period='late' if y>=2021 else 'early'
  def add(g,group,name):
   u=g[g.uniqueHit]
   res[group,str(name)]+=np.array([len(g),g.touched.sum(),g.bounce.sum(),g.broken.sum(),g.pending.sum(),len(u),u.bounce.sum(),u.broken.sum(),u.pending.sum(),u.reclaim.sum(),u.move.sum(),u.edge.sum(),u['wait'].sum()])
  for label,g in d.groupby('method',observed=True):
   add(g,period,label);add(g,'year'+str(y),label)
   if y>=2021:
    add(g[g.continuous],'cont',label);add(g[g.sameYear],'sameYear',label)
  u=d[d.uniqueHit].copy()
  mm=u.groupby(['month','side','method'],observed=True).bounce.agg(['size','sum']).reset_index();mm['period']=period;mc.append(mm)
  if y>=2021:
   near=d[d.method=='near']
   for col in ['side','peak','converted']:
    for value,v in near.groupby(col):add(v,col,value)
   for value,v in near[near.available==4].groupby(near.votes.clip(upper=3)):add(v,'votes',value)
   u['bin']=np.minimum(np.floor(4*u.edge),12)
   for label in ['random','peak','votes']:
    if label=='random':v=u[u.method.isin(['near','random'])].copy();v['test']=v.method.eq('near')
    elif label=='votes':v=u[(u.method=='near')&(u.available==4)].copy();v['test']=v.votes.ge(2)
    else:v=u[u.method=='near'].copy();v['test']=v.peak
    w=v.groupby(['side','bin','test']).bounce.agg(['size','mean']).unstack('test').dropna()
    if w.shape[1]==4 and len(w):
     weight=w['size'].min(axis=1)
     mt.append([k,label,y,len(w),weight.sum(),np.dot(weight,w['mean'][True]),np.dot(weight,w['mean'][False])])
  del d,u
  gc.collect()
 zone,snap,pk,three,cnt,new,flip,inside,ages=sums
 pd.DataFrame([[k,len(f),snap,zone,pk/zone,three/((len(f)-29)*2),1-cnt/((len(f)-29)*2),new/zone,flip,inside/cnt,ages/zone,tests]],columns='tf bars snapshots zones peaks three absent new flips inside meanAge tests'.split()).to_csv(base/f'coverage-{k}.csv',index=False)
 if flag:
  a=pd.concat(dist)
  pd.DataFrame([[k,len(a),a.isna().sum(),a.median(),a.quantile(.9),a.dropna().gt(.5).mean()]],columns='tf union missing medianChange p90Change overHalf'.split()).to_csv(base/f'version-{k}.csv',index=False)
 m=pd.DataFrame(mt,columns='tf control year cells weight treated baseline'.split())
 g=m.groupby(['tf','control'],as_index=False).sum();g.year=0
 m=pd.concat([m,g]);m['treated']/=m.weight;m['baseline']/=m.weight;m['delta']=m.treated-m.baseline
 m.to_csv(base/f'matched-{k}.csv',index=False)
 rng=np.random.default_rng(770);diff=[];months=pd.concat(mc)
 for label in ['early','late']:
  for side in [0,1,-1]:
   g=months[(months.period==label)&((months.side==side) if side else True)]
   ids=rng.integers(60,size=(5000,60))
   def stat(method):
    r=g[g.method==method].groupby('month')[['sum','size']].sum().reindex(range(60),fill_value=0).to_numpy()
    x=r[ids].sum(1);return r[:,0].sum()/r[:,1].sum(),x[:,0]/np.maximum(x[:,1],1)
   a,sa=stat('near')
   for method in ['random','fixed','best']:
    v,sv=stat(method)
    diff.append([k,label,side,method,a,v,a-v,*np.quantile(sa-sv,[.025,.975])])
 pd.DataFrame(diff,columns='tf period side comparator nearRate otherRate delta lo hi'.split()).to_csv(base/f'diff-{k}.csv',index=False)
 rows=[]
 for (group,name),row in res.items():
  n,t,b,r,p,u,ub,ur,up,fr,mv,ed,wt=row
  if n and t and u:rows.append([k,group,name,n,t/n,t,b/t,r/t,p/t,u,ub/u,ur/u,up/u,fr/ur if ur else np.nan,mv/u,ed/u,wt/u])
 pd.DataFrame(rows,columns='tf section group snapshots touchRate touches rawBounce rawBreak rawPending unique bounce broken pending fake moveATR edgeATR wait'.split()).to_csv(base/f'metrics-{k}.csv',index=False)
 print('OK',k,flag,int(zone),tests,flush=True)
if __name__=='__main__':
 for flag in [False,True]:
  for k in TF[::-1]:
   choose(flag)
   if (maps.R/f'out-{k}.parquet').exists() and not (maps.R/f'metrics-{k}.csv').exists():
    guard();summarize(k,flag)
