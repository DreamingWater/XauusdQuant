from maps import *
guard();rows=[]
for k in TF:
 parts=[]
 for y in range(2016,2026):
  d=pd.read_parquet(R/'exact'/f'out-{k}.parquet',columns=['year','method','uniqueHit','available','time','edge','near','far','atr','side','votes','result','move','peak','converted'],filters=[('year','==',y),('uniqueHit','==',True),('method','==','near')])
  d['wb']=np.floor(10*(d.near-d.far).abs()/d.atr+1e-6).clip(upper=10)
  d['db']=np.floor(d.edge*4).clip(upper=12)
  d['bounce']=(d.result==1).astype(int)
  d['ym']=d.time.dt.month+12*(y%5)-1
  for name in ['votes','peak','converted']:
   q=d[d.available==4].copy() if name=='votes' else d.copy()
   q['test']=q.votes.ge(2) if name=='votes' else q[name]
   z=q.groupby(['year','ym','side','db','wb','test']).agg(n=('result','size'),b=('bounce','sum'),m=('move','sum')).reset_index()
   z['name']=name;parts.append(z)
 x=pd.concat(parts)
 rng=np.random.default_rng(710)
 for (name,late),a in x.groupby(['name',x.year>=2021]):
  keys=['year','side','db','wb']
  group=a.groupby(keys+['test']).n.sum().unstack().dropna()
  w=group.min(axis=1)
  if not len(w):continue
  block=rng.integers(60,size=(5000,60))
  def get(v):
   z=a[a.test==v].join((w/group[v]).rename('weight'),on=keys).dropna()
   u=z[['b','m','n']].mul(z.weight,axis=0).groupby(z.ym).sum().reindex(range(60),fill_value=0).values
   t=u.sum(0);b=u[block].sum(1)
   return t[0]/t[2],t[1]/t[2],b[:,0]/np.maximum(.001,b[:,2])
  r0,m0,b0=get(False);r1,m1,b1=get(True)
  rows.append([k,name,late,w.sum(),r0,r1,r1-r0,*np.quantile(b1-b0,[.025,.975]),m1-m0])
 print(k,flush=True)
z=pd.DataFrame(rows,columns='tf factor late weight base rate diff low high moveDiff'.split())
print(z.query("factor=='votes'").round(4).to_string(index=False))
z.to_csv(R/'width.csv',index=False)
