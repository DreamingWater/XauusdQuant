from pipeline import *
def verify(k,flag):
 choose(flag)
 root=maps.R
 f=frame(k)
 d=pd.read_parquet(root/f'out-{k}.parquet',columns='j side edge near far atr touched wait complete uniqueHit result move reclaim year time method votes available'.split())
 assert d.year.between(2016,2025).all() and d.time.eq(f.index[d.j]).all()
 assert (d.near-d.far).mul(d.side).gt(0).all()
 assert d.loc[d.uniqueHit,'touched'].all()
 assert d.loc[~d.touched,'result'].eq(0).all()
 assert np.allclose((f.close.values[d.j]-d.near)*d.side/d.atr,d.edge)
 assert (d.votes<=d.available).all()
 assert not d.duplicated(['j','side','method']).any()
 b=f[['high','low','close']].to_numpy()
 total=0
 for m,g in d[d.complete].groupby('method',observed=True):
  for z in g.sample(min(500,len(g)),random_state=14).itertuples():
   total+=1
   h,l,c=b[z.j+1:z.j+15].T
   q=next((i for i in range(6) if (l[i]<=z.near if z.side>0 else h[i]>=z.near)),None)
   assert (q is not None)==z.touched
   if q is None:continue
   assert q+1==z.wait
   result=0;rec=False
   for i in range(q,q+6):
    if z.side*(c[i]-z.near)>=z.atr/2:result=1;break
    if z.side*(c[i]-z.far)<=-.1*z.atr:
     result=-1
     rec=any(z.side*(x-z.near)>=0 for x in c[i+1:i+4])
     break
   assert result==z.result and rec==z.reclaim and abs((c[q+5]-c[q])*z.side/z.atr-z.move)<1e-7
 print('audited',k,flag,total,flush=True)
 return total
if __name__=='__main__':
 guard()
 records=[]
 for flag in [False,True]:
  for k in TF[::-1]:
   guard();records.append([flag,k,verify(k,flag)])
 pd.DataFrame(records,columns=['fixed','tf','audited']).to_csv(R/'review.csv',index=False)
