from build import *
import time
gaps=dict(M5=10,M15=30,H1=120,H4=480,D1=4*1440)
def frame(k):return pd.read_parquet(R/(k+'.parquet'))
def database(k):
 dest=R/f'map-{k}.parquet'
 if dest.exists():return
 b=frame(k);ts=b.index.asi8//1000000000
 d=pd.concat([pd.read_parquet(R/f'{k}_{y}.parquet') for y in range(2016,2026)],ignore_index=True)
 j=d.j.to_numpy();s=d.side.to_numpy();v=d.center.to_numpy();a=d.atr.to_numpy();c=b.close.to_numpy()
 assert np.isfinite(d).all().all() and (d.low<=d.center).all() and (d.center<=d.high).all()
 d['dist']=(c[j]-v)*s/a
 d['near']=d.low.where(d.side<0,d.high)
 d['far']=d.high.where(d.side<0,d.low)
 d['edge']=(c[j]-d.near)*s/a
 assert d.dist.gt(0).all()
 d['rank']=d.groupby(['j','side']).dist.rank(method='first').astype('int8')
 d['strong']=d.groupby(['j','side']).score.rank(method='first',ascending=False).eq(1)
 assert d['rank'].max()<=10
 n=len(b);idx=np.full((n,2,int(d['rank'].max())),-1,np.int32)
 idx[j,(s>0).astype(int),d['rank']-1]=np.arange(len(d))
 ids=np.arange(len(d));valid=np.diff(ts,prepend=ts[0])[j]<=60*gaps[k]
 def nearest(delta,inv):
  out=np.full(len(d),-1,np.int32)
  for l in range(0,len(d),100000):
   sl=slice(l,l+100000)
   links=idx[np.minimum(j[sl]+delta,n-1),((s[sl]>0)^inv).astype(int)]
   dif=np.where(links>=0,np.abs(v[links]-v[sl,None]),np.inf)
   out[sl]=links[np.arange(len(links)),dif.argmin(axis=1)]
  return out
 prev=nearest(-1,False);nxt=nearest(1,False)
 matched=(prev>=0)&valid&(abs(v[prev]-v)<=.35*a)&(nxt[prev]==ids)
 flip=nearest(-1,True)
 d['flip']=(flip>=0)&valid&(abs(v[flip]-v)<=.35*a)&((c[j]-d.near.to_numpy()[flip])*s>0)
 d['converted']=d.flip & ~matched
 d['change']=np.where(matched,(v-v[prev])/a,np.nan)
 parent=np.where(matched,prev,ids)
 while np.any(parent!=parent[parent]):parent=parent[parent]
 d['birth']=j[parent].astype('int32');d['track']=parent.astype('int32');d['age']=(j-j[parent]).astype('int32')
 d['time']=b.index[j]
 d['j']=d.j.astype('int32');d['side']=d.side.astype('int8')
 for col in ['events','held']:d[col]=d[col].astype('int16')
 tmp=dest.with_suffix('.part');d.to_parquet(tmp,index=False,compression='zstd');tmp.replace(dest)
 print(k,len(d),d.j.nunique(),d.peak.mean(),d.converted.sum(),flush=True)
if __name__=='__main__':
 for k in TF[::-1]:
  if len(list(R.glob(k+'_*.parquet')))==10:
   guard();database(k)
