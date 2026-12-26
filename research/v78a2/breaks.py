from levels import *
guard()
s=pd.read_csv(O/'snapshots.csv',float_precision='round_trip').set_index('key')
z=pd.read_parquet(O/'zones.parquet')
T,x,A=frame('M5')
g=z[z.broken]
times=[]
for r in g.itertuples():
 u,v=T.searchsorted([r.asof,s.at[r.key,'D']],'right')
 hit=np.flatnonzero(x[3][u:v]<r.lo if r.side==1 else x[3][u:v]>r.hi)
 assert len(hit)
 times.append(T[u+hit[0]])
z['break_ms']=pd.Series(times,index=g.index,dtype='Int64')
z['break_ms']=z.break_ms.astype('Int64')
assert z.break_ms.notna().sum()==z.broken.sum()
z.to_parquet(O/'zone_history.parquet',index=False)
meta=[]
for tf in ['M5','M15','H1','H4','D1']:
 b=pd.read_parquet(O/(tf+'_bars.parquet'));pv=pd.read_parquet(O/(tf+'_pivots.parquet'))
 lv=pd.read_parquet(O/(tf+'_levels.parquet'))
 meta.append([tf,len(b),len(lv),int(lv.peak.sum()),len(pv)])
pd.DataFrame(meta,columns=['tf','bars','levels','peak','pivots']).to_csv(O/'inventory.csv',index=False)
print(len(g),meta)
guard()
