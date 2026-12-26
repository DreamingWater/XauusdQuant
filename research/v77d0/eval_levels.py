from maps import *
def select(k):
 d=pd.read_parquet(R/f'map-{k}.parquet',columns=['j','side','edge','near','far','atr','score','peak','age','converted','track','time'])
 d=d[d.edge.between(.1,6)]
 assert np.all(d.groupby(['j','side']).score.diff().fillna(0)<=0)
 best=d.drop_duplicates(['j','side'])
 near=d.sort_values('edge',kind='stable').drop_duplicates(['j','side'])
 return pd.concat([near.assign(method='near'),best.assign(method='best')],ignore_index=True).sort_values(['method','j','side']).reset_index(drop=True)
def resonance(k,d):
 out=np.zeros(len(d),np.int8);avail=out.copy()
 low=np.minimum(d.near,d.far).values;hi=np.maximum(d.near,d.far).values
 for key in TF:
  if key==k:continue
  f=frame(key)
  b=pd.read_parquet(R/f'map-{key}.parquet',columns=['j','side','low','high','rank'])
  hit=f.index.searchsorted(d.time,'right')-1
  valid=(hit>=29)&((pd.DatetimeIndex(d.time)-f.index[hit]).total_seconds().to_numpy()<=(gaps[key]*60))
  avail+=valid
  ok=np.zeros(len(d),bool)
  for rank in range(1,b['rank'].max()+1):
   z=b[b['rank']==rank]
   if not len(z):continue
   ix=np.full(len(f)*2,-1,np.int32);ix[2*z.j+(z.side>0).astype(int)]=np.arange(len(z))
   ids=ix[hit*2+(d.side.values>0)]
   ok|=valid&(ids>=0)&(z.low.values[ids]<=hi)&(z.high.values[ids]>=low)
  out+=ok
 d['votes']=out;d['available']=avail
def evaluate(k):
 b=frame(k);c=b.close.to_numpy();hi=b.high.to_numpy();lo=b.low.to_numpy();n=len(b)
 raw=select(k)
 resonance(k,raw)
 dst=R/f'out-{k}.parquet'
 if dst.exists():return
 base=raw[raw.method=='near']
 rng=np.random.default_rng(7700+TF.index(k))
 edge=np.maximum(.1,np.floor(base.edge*2)/2);rr=edge+(np.floor(base.edge*2)/2+.5-edge)*rng.random(len(base))
 sets=[raw]
 for label,dist in [('random',rr),('fixed',1.)]:
  alt=base.copy()
  alt['method']=label;alt['edge']=dist
  alt['near']=c[alt.j]-alt.side*dist*alt.atr
  alt['far']=alt.near+base.far-base.near
  alt[['votes','available','age','track']]=-1
  alt['score']=np.nan;alt['peak']=False;alt['converted']=False
  sets.append(alt)
 gap=np.r_[0,(np.diff(b.index.asi8)/6e10>gaps[k]).cumsum()]
 arr=[]
 for g in sets:
  for start in range(0,len(g),100000):
   v=g.iloc[start:start+100000].copy()
   j=v.j.to_numpy();s=v.side.to_numpy();a=v.atr.to_numpy()
   near=v.near.to_numpy();far=v.far.to_numpy()
   end=j+14
   ok=end<n
   v['complete']=ok
   v['continuous']=ok&(gap[np.minimum(end,n-1)]==gap[j])
   first=np.zeros(len(j),np.int32)
   for i in range(1,7):
    q=np.minimum(j+i,n-1)
    hit=np.where(s==1,lo[q]<=near,hi[q]>=near)
    first[(first==0)&hit&ok]=i
   touch=j+first
   result=np.zeros(len(j),np.int8);step=np.zeros(len(j),np.int8)
   for i in range(6):
    price=c[np.minimum(touch+i,n-1)]
    test=np.select([s*(price-near)>=.5*a,s*(price-far)<=-.1*a],[1,-1],0)
    use=(first>0)&(result==0)&(test!=0)
    result[use]=test[use];step[use]=i
   reclaim=np.zeros(len(j),bool)
   for i in range(1,4):
    reclaim|=(result==-1)&(s*(c[np.minimum(touch+step+i,n-1)]-near)>=0)
   v['wait']=first;v['touched']=first>0;v['indexTouch']=np.where(first>0,touch,-1)
   v['result']=result;v['decideBars']=np.where(result!=0,step,-1);v['reclaim']=reclaim
   v['move']=np.where(first>0,s*(c[np.minimum(touch+5,n-1)]-c[touch])/a,np.nan)
   v['year']=v.time.dt.year
   v['sameYear']=ok&(b.index.year.to_numpy()[np.minimum(end,n-1)]==v.year.to_numpy())
   arr.append(v)
 full=pd.concat(arr,ignore_index=True)
 full['uniqueHit']=full.touched&~full.duplicated(['method','side','indexTouch'],keep='last')
 full['method']=full.method.astype('category')
 full.to_parquet(dst,compression='zstd',index=False)
 print(k,len(full),full.uniqueHit.sum(),flush=True)
if __name__=='__main__':
 for k in TF[::-1]:
  guard();evaluate(k)
