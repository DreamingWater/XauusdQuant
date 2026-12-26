from pipeline import *
import inspect,pyarrow as pa,pyarrow.parquet as pq,gc,msvcrt
def compact(k):
 dest=maps.R/f'map-{k}.parquet'
 if dest.exists():return
 src=inspect.getsource(database)
 src=src[:src.index(' tmp=dest')]+""" return d
"""
 src=src.replace('def database(k):','def part(k,y,d):')
 src=src.replace(next(i for i in src.splitlines() if 'd=pd.concat' in i),' d=d.reset_index(drop=True)')
 ns=vars(maps).copy()
 exec(src,ns)
 tmp=dest.with_suffix('.part')
 carry=None;pointer=0
 for y in range(2016,2026):
  d=pd.read_parquet(maps.R/f'{k}_{y}.parquet')
  n=len(d);prefix=0
  if carry is not None:
   prefix=len(carry)
   d=pd.concat([carry[d.columns],d],ignore_index=True)
  p=ns['part'](k,y,d)
  parent=p.track.values.copy()
  ids=parent+pointer-prefix
  if prefix:
   mask=parent<prefix
   ids[mask]=carry.track.values[parent[mask]]
   p.loc[mask,'birth']=carry.birth.values[parent[mask]]
   p['age']=p.j-p.birth
  p['track']=ids.astype('int32')
  p=p.iloc[prefix:]
  carry=p[p.j==p.j.max()].copy()
  pointer+=n
  tab=pa.Table.from_pandas(p,preserve_index=False)
  if y==2016:writer=pq.ParquetWriter(tmp,tab.schema,compression='zstd')
  writer.write_table(tab,row_group_size=65536)
  del d,p,tab,ids,parent
  gc.collect()
 writer.close();tmp.replace(dest);print('MAP',dest,pointer,flush=True)
def limited(k):
 dest=maps.R/f'out-{k}.parquet'
 if dest.exists():return
 src=inspect.getsource(ev.select)+'\n'+inspect.getsource(ev.resonance)+'\n'+inspect.getsource(ev.evaluate)
 src=src.replace("columns=['j','side','edge'","filters=[('j','>=',L),('j','<',H+6)],columns=['j','side','edge'")
 src=src.replace("  b=pd.read_parquet(R/f'map-{key}","  start=max(0,f.index.searchsorted(d.time.min())-1);end=f.index.searchsorted(d.time.max(),'right')\n  b=pd.read_parquet(R/f'map-{key}")
 src=src.replace("columns=['j','side','low'","filters=[('j','>=',start),('j','<',end)],columns=['j','side','low'")
 src=src.replace("np.random.default_rng(7700+TF.index(k))","np.random.default_rng(7700+TF.index(k)+100*(year-2016))")
 src=src[:src.index(' full.to_parquet')]+""" return full[full.j<H].copy()
"""
 src=src.replace("  for rank in range(1,b['rank'].max()+1):","  if not len(b):continue\n  for rank in range(1,int(b['rank'].max())+1):")
 ns=vars(ev).copy()
 exec(src,ns)
 b=frame(k)
 tmp=dest.with_suffix('.part')
 for year in range(2016,2026):
  ix=np.flatnonzero(b.index.year==year)
  ns.update(L=int(ix[0]),H=int(ix[-1])+1,year=year)
  d=ns['evaluate'](k)
  tab=pa.Table.from_pandas(d,preserve_index=False)
  if year==2016:writer=pq.ParquetWriter(tmp,tab.schema,compression='zstd')
  writer.write_table(tab,row_group_size=64000)
  print('EVAL',k,year,len(d),flush=True)
  del d,tab
  gc.collect()
 writer.close();tmp.replace(dest)
if __name__=='__main__':
 guard();lock=open(R/'analysis.lock','a+b');msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
 for flag in [False,True]:
  choose(flag)
  for k in TF[::-1]:
   if len(list(maps.R.glob(k+'_*.parquet')))==10:
    if not (maps.R/f'map-{k}.parquet').exists():guard();compact(k)
  if all((maps.R/f'map-{k}.parquet').exists() for k in TF):
   for k in TF[::-1]:
    if not (maps.R/f'out-{k}.parquet').exists():guard();limited(k)
