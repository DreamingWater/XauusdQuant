from pipeline import *
def validate_maps(k):
 d=pd.read_parquet(R/'exact'/f'map-{k}.parquet',columns=['j','side','rank','strong','dist','time','center','score','age','track','birth','edge','atr'])
 assert d.time.eq(pd.read_parquet(R/'exact'/f'{k}.parquet').index[d.j]).all()
 assert (d.j-d.birth==d.age).all() and (d.track<=d.index).all()
 groups=d.groupby(['j','side'])
 assert groups.strong.sum().eq(1).all()
 assert np.allclose(d.loc[d.strong,'score'],groups.score.max().reindex(pd.MultiIndex.from_frame(d.loc[d.strong,['j','side']])).values)
 assert d['rank'].eq(groups.dist.rank(method='first')).all()
 tr=d.groupby('track')
 assert tr.side.nunique().max()==1 and tr.j.diff().dropna().eq(1).all()
 assert (tr.center.diff().abs().fillna(0)<=.35*d.atr+1e-8).all()
 z=d.loc[d['rank']==1,['j','side','center','atr']]
 del tr,d,groups
 a=pd.read_parquet(R/f'map-{k}.parquet',columns=['j','side','center','rank'])
 b=z.merge(a[a['rank']==1],on=['j','side'],how='outer',validate='1:1')
 q=(b.center_x-b.center_y).abs()/b.atr
 return [k,len(q),q.isna().sum(),q.median(),q.quantile(.9),q.dropna().gt(.5).mean()]
def stratify(k):
 d=pd.read_parquet(R/'exact'/f'out-{k}.parquet',columns='method year month time side votes available peak edge result uniqueHit touched complete'.replace(' month','').split())
 d=d[d.complete & (d.year>=2021)&d.uniqueHit].copy()
 rows=[]
 d['bin']=np.minimum(np.floor(4*d.edge),12)
 d['bounce']=d.result.eq(1)
 for name in ['random','votes','peak']:
  if name=='random':
   v=d[d.method.isin(['near','random'])].copy();v['test']=v.method=='near'
  elif name=='votes':
   v=d[(d.method=='near') & (d.available==4)].copy();v['test']=v.votes>=2
  else:
   v=d[d.method=='near'].copy();v['test']=v.peak
  t=v.groupby(['year','side','bin','test']).bounce.agg(['size','mean']).unstack('test')
  if t.shape[1]<4:continue
  for y in [0,2021,2022,2023,2024,2025]:
   a=t if y==0 else t[t.index.get_level_values(0)==y]
   a=a.dropna()
   if not len(a):continue
   n=a['size'].min(axis=1);p=np.average(a['mean'][True],weights=n);b=np.average(a['mean'][False],weights=n)
   rows.append([k,name,y,len(a),n.sum(),p,b,p-b])
 return rows
if __name__=='__main__':
 a=[];b=[]
 for k in TF[::-1]:
  guard()
  a.append(validate_maps(k))
  b.extend(stratify(k))
  print(a[-1],flush=True)
 pd.DataFrame(a,columns='tf union missing medianChange p90Change overHalf'.split()).to_csv(R/'version.csv',index=False)
 pd.DataFrame(b,columns='tf control year cells weight treated baseline delta'.split()).to_csv(R/'matched.csv',index=False)
